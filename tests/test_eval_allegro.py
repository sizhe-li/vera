"""Allegro client against a stand-in for AllegroRunner.run_episode (no Allegro environment needed)."""
import dataclasses
import json
import sys
import types

import numpy as np
import pytest

from vera.eval import allegro
from vera.server.protocol import BasePolicy as ServedPolicy
from vera.server.protocol import VeraServerConfig
from tests.helpers import serve_in_thread


@dataclasses.dataclass
class FakeRunnerCfg:
    env_name: str
    direction: str = "clockwise"
    env_configs: dict | None = None


class FakeRunner:
    episodes = []
    configs = []

    def __init__(self, cfg):
        self.cfg = cfg
        FakeRunner.configs.append(cfg)

    def run_episode(self, policy, seed, horizon, direction, sampler_seed=None):
        policy.reset(sampler_seed=sampler_seed)
        FakeRunner.episodes.append((seed, horizon, direction))
        reached = seed % 3 == 0
        return {
            "seed": seed, "success": reached, "first_success_step": 4 if reached else None,
            "end_reason": "goal" if reached else ("out_of_bounds" if seed % 3 == 1 else "timeout"),
            "steps": 4 if reached else horizon, "seconds": 0.25, "start": np.zeros(7), "goal": np.ones(7),
            "goal_threshold": 0.05, "rgb_renderer": "ExampleRenderer",
        }


class RecordingPolicy(ServedPolicy):
    def __init__(self):
        self.resets = []

    def infer(self, obs):
        return {"action": np.zeros((1, 16), dtype=np.float32)}

    def reset(self, reset_info):
        self.resets.append(dict(reset_info))


def _serve(policy):
    config = VeraServerConfig(image_resolution=None, view_keys=["camera_0", "camera_1", "camera_2"], view_widths=[],
                              proprio_keys=["q_robot"], needs_prompt=True, context_frames=9, embodiment="allegro")
    return serve_in_thread(policy, config)


def test_client_rows_follow_the_runner_result(tmp_path, monkeypatch):
    fake = types.ModuleType("vera.env_runner.allegro_runner")
    fake.AllegroRunner, fake.AllegroRunnerCfg = FakeRunner, FakeRunnerCfg
    monkeypatch.setitem(sys.modules, "vera.env_runner.allegro_runner", fake)
    served = RecordingPolicy()
    out = tmp_path / "allegro.jsonl"
    env_config = tmp_path / "counterclockwise.yaml"
    env_config.write_text("env: {}\n")

    allegro.main(["--server", _serve(served), "--direction", "counterclockwise", "--env-config", str(env_config),
                  "--prompt", "turn the cube", "--seeds", "42:92", "--horizon", "30", "--seed-base", "2",
                  "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert (FakeRunner.configs[-1].direction, FakeRunner.configs[-1].env_configs) == (
        "counterclockwise", {"counterclockwise": str(env_config)})
    assert FakeRunner.episodes == [(seed, 30, "counterclockwise") for seed in range(42, 92)]
    assert [r["env_seed"] for r in rows] == list(range(42, 92))
    assert rows[0]["start_id"] == "seed_42" and rows[0]["config"]["split"] == "env seeds 42-91"
    assert [r["sampler_seed"] for r in rows] == [2 + 1000 * i for i in range(50)]
    assert [m.get("sampler_seed") for m in served.resets] == [2 + 1000 * i for i in range(50)]

    first, second = rows[0], rows[1]
    assert first["outcomes"] == {"allegro_goal": {"success": True, "first_step": 4}}
    assert (first["end_reason"], first["steps"], first["goal"]) == ("goal", 4, [1.0] * 7)
    assert (first["goal_threshold"], first["rgb_renderer"]) == (0.05, "ExampleRenderer")
    assert second["outcomes"]["allegro_goal"]["success"] is False and second["end_reason"] == "out_of_bounds"
    assert first["config"]["direction"] == "counterclockwise" and first["config"]["horizon"] == 30
    assert first["config"]["client"]["env_config"] == "counterclockwise.yaml"
    assert len(first["config"]["client"]["env_config_sha256_prefix"]) == 16
    assert first["config"]["client"]["prompt"] == "turn the cube"


class FakeRunnerWithConfigs(FakeRunner):
    """Like a runner built without env_configs: it has found a config per direction itself."""

    env_configs = {}

    def __init__(self, cfg):
        super().__init__(cfg)
        self.env_configs = dict(FakeRunnerWithConfigs.env_configs)


def test_client_without_env_config_records_the_runner_config(tmp_path, monkeypatch):
    fake = types.ModuleType("vera.env_runner.allegro_runner")
    fake.AllegroRunner, fake.AllegroRunnerCfg = FakeRunnerWithConfigs, FakeRunnerCfg
    monkeypatch.setitem(sys.modules, "vera.env_runner.allegro_runner", fake)
    found = tmp_path / "eval_clockwise.yaml"
    found.write_text("env: {}\n")
    monkeypatch.setattr(FakeRunnerWithConfigs, "env_configs", {"clockwise": str(found)})
    monkeypatch.setattr(FakeRunner, "episodes", [])
    monkeypatch.setattr(FakeRunner, "configs", [])
    out = tmp_path / "allegro.jsonl"

    allegro.main(["--server", _serve(RecordingPolicy()), "--direction", "clockwise", "--prompt", "turn the cube",
                  "--seeds", "3:4", "--horizon", "5", "--out", str(out)])
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert FakeRunner.configs[-1].env_configs is None
    assert row["config"]["client"]["env_config"] == "eval_clockwise.yaml"
    assert row["config"]["client"]["env_config_sha256_prefix"] == allegro.file_sha256(found)[:16]


def test_client_needs_a_prompt():
    with pytest.raises(SystemExit):
        allegro.build_parser().parse_args(["--server", "h:1", "--direction", "clockwise", "--env-config", "c.yaml",
                                           "--seeds", "0:5", "--horizon", "5", "--out", "a.jsonl"])


@pytest.mark.parametrize("text", ["5", "5:", ":5", "5:5", "a:b"])
def test_client_needs_a_seed_range(text):
    with pytest.raises(SystemExit):
        allegro.build_parser().parse_args(["--server", "h:1", "--direction", "clockwise", "--env-config", "c.yaml",
                                           "--prompt", "p", "--seeds", text, "--horizon", "5", "--out", "a.jsonl"])
