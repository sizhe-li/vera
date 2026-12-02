"""The Allegro runner and the evaluation client against the real Allegro-Sim environment.

Nothing is configured: the runner finds the environment package (allegro_env/) by itself.
The policy is a stand-in that returns zero joint deltas, so the hand holds its pose and no
checkpoint or GPU is needed. Each episode is two env steps.

The tests are skipped unless the environment package is installed
(pip install -e ./allegro_env) and its renderer can use the X display that DISPLAY names.
On a machine without a display:

    xvfb-run -a -s "-screen 0 1280x1024x24 +extension GLX +render -noreset" \\
        python -m pytest tests/test_allegro_end_to_end.py
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from vera.env_runner import allegro_runner
from vera.env_runner.allegro_runner import AllegroRunner, AllegroRunnerCfg
from vera.eval import allegro
from vera.eval.starts import file_sha256
from vera.policy.base_policy import BasePolicy, PolicyOutput
from vera.server.protocol import BasePolicy as ServedPolicy
from vera.server.protocol import VeraServerConfig
from tests.helpers import serve_in_thread

CAMERAS = ["camera_0", "camera_1", "camera_2"]
DIRECTIONS = ["clockwise", "counterclockwise"]
HORIZON = 2

_missing = [name for name in (allegro_runner.DEFAULT_ENV_PACKAGE, "pydrake") if importlib.util.find_spec(name) is None]
pytestmark = [
    pytest.mark.skipif(bool(_missing), reason=f"the Allegro-Sim environment package is not installed ({_missing})"),
    pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="the environment's cameras need an X display"),
]

# Builds the environment's renderer and nothing else. "ready" tells a renderer that cannot
# use the display from an import that fails.
_DISPLAY_PROBE = "from pydrake.geometry import MakeRenderEngineGl as make; print('ready', flush=True); make()"
_DISPLAY_PROBE_SECONDS = 120


@pytest.fixture(scope="module", autouse=True)
def display_opens():
    """Skip the module when the renderer cannot use the display that DISPLAY names.

    Drake ends the interpreter when it cannot open the display, so the check runs in a
    subprocess.
    """
    display = os.environ["DISPLAY"]
    try:
        probe = subprocess.run([sys.executable, "-c", _DISPLAY_PROBE], capture_output=True, text=True,
                               timeout=_DISPLAY_PROBE_SECONDS)
    except subprocess.TimeoutExpired:
        pytest.skip(f"the renderer did not start on the display {display!r} within {_DISPLAY_PROBE_SECONDS} s")
    if probe.returncode != 0 and "ready" in probe.stdout:
        lines = probe.stderr.strip().splitlines()
        pytest.skip(f"the renderer cannot use the display {display!r}: {lines[-1] if lines else probe.returncode}")


class ZeroDeltaPolicy(BasePolicy):
    cfg = None
    device = torch.device("cpu")

    def __init__(self):
        self.observations = []

    def reset(self, sampler_seed=None):
        self.observations.clear()

    def predict_action(self, obs):
        self.observations.append(obs)
        return PolicyOutput(action=np.zeros((obs.rgb.shape[0], 16), dtype=np.float32), info=None)


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(allegro_runner.ENV_MODULES_VARIABLE, raising=False)
        patch.delenv(allegro_runner.ENV_CONFIGS_VARIABLE, raising=False)
        runner = AllegroRunner(
            AllegroRunnerCfg(
                env_name="allegro", max_episode_steps=HORIZON,
                save_videos=False, save_trajectory=False, save_rrd=False,
            ),
            device=torch.device("cpu"),
        )
        yield runner
        runner.close()


@pytest.fixture(scope="module")
def episodes(runner):
    """One two-step episode per turn direction from env seed 0, with the policy that ran it."""
    out = {}
    for direction in DIRECTIONS:
        policy = ZeroDeltaPolicy()
        result = runner.run_episode(policy, seed=0, horizon=HORIZON, direction=direction)
        out[direction] = (result, list(policy.observations))
    return out


def _yaw_from_start_to_goal(result) -> float:
    """Signed angle about world z of the rotation that takes the start orientation to the goal's."""
    from scipy.spatial.transform import Rotation

    def rotation(q_u):
        w, x, y, z = q_u[:4]
        return Rotation.from_quat([x, y, z, w])

    turn = (rotation(result["goal"]["q_u"]) * rotation(result["start"]["q_u"]).inv()).as_rotvec()
    assert np.linalg.norm(turn[:2]) < 1e-6, "the goal is the start turned about world z"
    return float(turn[2])


def test_the_runner_uses_the_packaged_environment(runner):
    assert sorted(runner.env_configs) == DIRECTIONS
    for direction in DIRECTIONS:
        assert runner.env_configs[direction].endswith(f"eval_{direction}.yaml")
    assert runner.camera_names == CAMERAS
    assert runner.policy_view_keys == CAMERAS
    assert runner.rgb_renderer == "RenderEngineGl"
    assert runner.goal_threshold == 0.06
    assert runner.single_action_shape == (10, 16)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_one_episode_with_zero_actions(episodes, direction):
    result, observations = episodes[direction]
    print(json.dumps({"direction": direction, **{k: v for k, v in result.items() if k != "seconds"}}))

    assert (result["seed"], result["steps"], result["end_reason"]) == (0, HORIZON, "timeout")
    assert result["success"] is False and result["first_success_step"] is None
    assert (result["goal_threshold"], result["rgb_renderer"]) == (0.06, "RenderEngineGl")
    assert len(result["start"]["q_a"]) == 16
    assert len(result["start"]["q_u"]) == 7 and len(result["goal"]["q_u"]) == 7

    assert len(observations) == HORIZON
    for obs in observations:
        assert obs.rgb.shape == (1, 128, 384, 3)
        assert obs.view_keys == CAMERAS and obs.view_widths == [128, 128, 128]
        assert obs.q_robot.shape == (1, 16)
    # The views show the scene: no view is a single flat colour.
    for view in np.split(np.asarray(observations[0].rgb[0], dtype=np.float32), 3, axis=1):
        assert view.std() > 0
    # With zero deltas the hand stays at its start pose.
    np.testing.assert_allclose(observations[-1].q_robot[0], result["start"]["q_a"], atol=0.05)


def test_the_two_directions_share_the_start_and_turn_opposite_ways(episodes):
    clockwise, counterclockwise = (episodes[direction][0] for direction in DIRECTIONS)
    assert clockwise["start"] == counterclockwise["start"]
    # A quarter turn, with up to 0.1 rad of extra yaw on the start and on the goal.
    assert _yaw_from_start_to_goal(clockwise) == pytest.approx(-np.pi / 2, abs=0.25)
    assert _yaw_from_start_to_goal(counterclockwise) == pytest.approx(np.pi / 2, abs=0.25)


def test_run_plays_the_vector_env(runner):
    results = runner.run(ZeroDeltaPolicy(), seeds=[0])
    assert results["end_reasons"] == ["timeout"]
    assert results["env_successes"].tolist() == [False]
    assert results["episode_steps"].tolist() == [HORIZON]
    assert (results["goal_threshold"], results["rgb_renderer"]) == (0.06, "RenderEngineGl")


class ZeroDeltaServedPolicy(ServedPolicy):
    def infer(self, obs):
        return {"action": np.zeros((1, 16), dtype=np.float32)}

    def reset(self, reset_info):
        pass


def test_the_evaluation_client_needs_no_env_settings(runner, tmp_path, monkeypatch):
    monkeypatch.delenv(allegro_runner.ENV_MODULES_VARIABLE, raising=False)
    monkeypatch.delenv(allegro_runner.ENV_CONFIGS_VARIABLE, raising=False)
    config = VeraServerConfig(image_resolution=None, view_keys=CAMERAS, view_widths=[], proprio_keys=["q_robot"],
                              needs_prompt=True, context_frames=9, embodiment="allegro")
    out = tmp_path / "allegro.jsonl"
    allegro.main(["--server", serve_in_thread(ZeroDeltaServedPolicy(), config), "--direction", "counterclockwise",
                  "--prompt", "turn the cube", "--seeds", "0:1", "--horizon", str(HORIZON), "--out", str(out)])

    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    print(json.dumps({k: row[k] for k in ("start_id", "env_seed", "outcomes", "end_reason", "steps", "rgb_renderer")}))
    assert (row["start_id"], row["env_seed"], row["end_reason"], row["steps"]) == ("seed_0", 0, "timeout", HORIZON)
    assert row["outcomes"] == {"allegro_goal": {"success": False, "first_step": None}}
    assert (row["goal_threshold"], row["rgb_renderer"]) == (0.06, "RenderEngineGl")
    client = row["config"]["client"]
    packaged = runner.env_configs["counterclockwise"]
    assert client["env_config"] == "eval_counterclockwise.yaml"
    assert client["env_config_sha256_prefix"] == file_sha256(packaged)[:16]
