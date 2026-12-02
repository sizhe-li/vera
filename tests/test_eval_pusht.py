"""PushT: the runner on explicit start states and the evaluation client against a dummy server."""
import dataclasses
import json
import warnings

import numpy as np
import pytest

pytest.importorskip("gym_pusht")

import torch  # noqa: E402

from vera.env_runner.pusht_runner import PushTRunner, PushtRunnerCfg  # noqa: E402
from vera.eval import pusht  # noqa: E402
from vera.eval.rules import RULES  # noqa: E402
from vera.eval.starts import PUSHT_PAPER_FRAMES, load_starts  # noqa: E402
from vera.policy.base_policy import BasePolicy, PolicyOutput  # noqa: E402
from vera.server.protocol import BasePolicy as ServedPolicy  # noqa: E402
from vera.server.protocol import VeraServerConfig  # noqa: E402
from tests.helpers import serve_in_thread  # noqa: E402


class ConstantPolicy(BasePolicy):
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)
        self.reset_seeds = []

    def reset(self, sampler_seed=None):
        self.reset_seeds.append(sampler_seed)

    def predict_action(self, obs):
        return PolicyOutput(action=np.tile(self.action, (len(obs.rgb), 1)), info=None)


def _runner(steps, n_envs=1, threshold=0.82):
    cfg = PushtRunnerCfg(
        env_name="pusht", num_env_train=n_envs, num_env_eval=0, max_episode_steps=steps,
        success_threshold=threshold, save_videos=False, save_trajectory=False, save_rrd=False,
        log_step_debug=False,
    )
    return PushTRunner(cfg, device=torch.device("cpu"))


def test_runner_starts_every_env_from_its_own_state():
    starts = load_starts("pusht", "development")[:2]
    states = [s["state"] for s in starts]
    runner = _runner(steps=3, n_envs=2)
    assert np.allclose(runner._reset_to_states(states)["state"], states, atol=1e-4)

    policy = ConstantPolicy([0.0, 0.0])
    out = runner.run(policy, starts=states, sampler_seed=7)
    assert policy.reset_seeds == [7]
    for start, trace in zip(starts, out["coverage"]):
        assert len(trace) == 3
        assert trace[0] == pytest.approx(start["coverage_at_start"], abs=1e-4)

    with pytest.raises(ValueError, match="start states"):
        runner.run(policy)


def test_termination_threshold_changes_only_where_the_episode_ends():
    start = load_starts("pusht", "paper")[0]["state"]
    traces = [
        _runner(steps=6, threshold=threshold).run(ConstantPolicy([0.3, -0.2]), starts=[start])["coverage"][0]
        for threshold in (0.82, 0.95)
    ]
    assert len(traces[0]) == 6 and traces[0] == traces[1]

    on_goal = [100.0, 100.0, 256.0, 256.0, np.pi / 4]
    out = _runner(steps=6, threshold=0.95).run(ConstantPolicy([0.0, 0.0]), options={"reset_to_state": on_goal})
    assert len(out["coverage"][0]) == 1 and out["coverage"][0][0] > 0.95


class ZeroActionPolicy(ServedPolicy):
    def __init__(self):
        self.resets = []

    def infer(self, obs):
        return {"action": np.zeros((3, 2), dtype=np.float32)}

    def reset(self, reset_info):
        self.resets.append(dict(reset_info))


@dataclasses.dataclass
class _Config(VeraServerConfig):
    planner: str = "dummy-planner"
    idm: str = "dummy-idm"
    tracker_built: str | None = None
    sample_steps: int = 70
    n_action_steps: int = 3
    teacache: float | None = None


def _serve(policy, **fields):
    config = _Config(image_resolution=None, view_keys=["image"], view_widths=[], proprio_keys=[],
                     needs_prompt=False, context_frames=3, embodiment="pusht", **fields)
    return serve_in_thread(policy, config)


def test_client_sends_episode_seeds_and_resumes(tmp_path, monkeypatch, capsys):
    # Short rule windows keep the rollouts short; the client evaluates every rule that fits.
    monkeypatch.setitem(RULES, "pusht_standard", dataclasses.replace(RULES["pusht_standard"], window=3))
    monkeypatch.setitem(RULES, "pusht_paper_v1", dataclasses.replace(RULES["pusht_paper_v1"], window=2))
    served = ZeroActionPolicy()
    out = tmp_path / "paper.jsonl"
    args = ["--server", _serve(served), "--starts", "paper", "--rule", "pusht_paper_v1", "--seed-base", "5",
            "--out", str(out)]

    pusht.main(args + ["--horizon", "3"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["start_id"] for r in rows] == [f"paper_{frame}" for frame in PUSHT_PAPER_FRAMES]
    assert [r["sampler_seed"] for r in rows] == [5 + 1000 * i for i in range(16)]
    assert [m["sampler_seed"] for m in served.resets] == [r["sampler_seed"] for r in rows]
    assert set(rows[0]["outcomes"]) == {"pusht_standard", "pusht_paper_v1"} and len(rows[0]["trace"]) == 3
    assert rows[0]["server"]["sample_steps"] == 70 and rows[0]["config"]["terminate_at"] == 0.95
    assert "pusht_paper_v1" in capsys.readouterr().out

    pusht.main(args + ["--horizon", "3", "--repeats", "2"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 32 and sorted({r["repeat"] for r in rows}) == [0, 1]

    with pytest.raises(ValueError, match="another file"):
        pusht.main(args + ["--horizon", "4"])


def test_paper_preset_lists_the_settings_that_differ():
    preset = pusht.PRESETS["paper_v1"]
    recipe = dict(preset.server)
    assert pusht.preset_mismatch(preset, recipe) == {}
    assert pusht.preset_mismatch(preset, {**recipe, "lam": 1.0}) == {"lam": (5.0, 1.0)}
    assert set(pusht.preset_mismatch(preset, {})) == set(recipe)


def test_paper_preset_checks_the_server_recipe(tmp_path):
    address = _serve(ZeroActionPolicy(), sample_steps=100, n_action_steps=2)
    with pytest.raises(SystemExit, match="needs a server"):
        pusht.main(["--server", address, "--preset", "paper_v1", "--out", str(tmp_path / "a.jsonl")])
    with pytest.raises(SystemExit):
        pusht.main(["--server", address, "--preset", "paper_v1", "--starts", "test", "--out", str(tmp_path / "b.jsonl")])


def test_step_logging_is_off_by_default():
    assert PushtRunnerCfg(env_name="pusht").log_step_debug is False


def test_image_wrapper_observations_match_its_space():
    from gymnasium.utils.env_checker import check_env
    from vera.env_runner.env_wrappers.pusht_env import VeraPushTEnv
    from vera.env_runner.env_wrappers.pusht_image_env import PushTImageEnv

    base = VeraPushTEnv(
        obs_type="state", render_mode="rgb_array", visualization_width=96, visualization_height=96,
        observation_width=96, observation_height=96, control_type="velocity", render_action=False,
    )
    env = PushTImageEnv(base, render_size=32)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
    messages = [str(w.message) for w in record]
    assert not [m for m in messages if "obs returned" in m or "not within the observation space" in m], messages
