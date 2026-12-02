"""MimicGen: stored starts load into the environment's own model, and the client runs them.

The runner tests use a small dataset file that holds only what the runner reads from
stack_d0.hdf5 (env arguments and observation shapes), with a stored start as its demo.
"""
import dataclasses
import json
import warnings

import numpy as np
import pytest

pytest.importorskip("robosuite")
pytest.importorskip("mimicgen")

import h5py  # noqa: E402
import torch  # noqa: E402

from vera.env_runner.mimicgen_runner import MimicgenRunner, MimicgenRunnerCfg  # noqa: E402
from vera.eval import mimicgen as mimicgen_eval  # noqa: E402
from vera.eval.starts import load_document, load_starts  # noqa: E402
from vera.policy.base_policy import BasePolicy, PolicyOutput  # noqa: E402
from vera.server.protocol import BasePolicy as ServedPolicy  # noqa: E402
from vera.server.protocol import VeraServerConfig  # noqa: E402
from tests.helpers import serve_in_thread  # noqa: E402

VIEWS = ["agentview_image", "robot0_eye_in_hand_image"]


def _env_meta():
    doc = load_document("mimicgen")
    return {"env_name": doc["env_name"], "type": 1, "env_kwargs": doc["env_kwargs"]}


@pytest.fixture
def dataset(tmp_path):
    state = np.asarray(load_starts("mimicgen", "development")[0]["state"])
    path = tmp_path / "stack_d0_small.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps(_env_meta())
        demo = data.create_group("demo_0")
        obs = demo.create_group("obs")
        for key in VIEWS:
            obs.create_dataset(key, data=np.zeros((3, 84, 84, 3), dtype=np.uint8))
        for key, dim in (("robot0_eef_pos", 3), ("robot0_eef_quat", 4), ("robot0_gripper_qpos", 2)):
            obs.create_dataset(key, data=np.zeros((3, dim)))
        demo.create_dataset("actions", data=np.zeros((3, 7)))
        demo.create_dataset("states", data=np.stack([state] * 3))
    return str(path)


def test_stored_states_load_exactly_into_the_envs_own_model():
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.obs_utils as ObsUtils

    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["robot0_eef_pos"], "rgb": []}})
    env = EnvUtils.create_env_from_metadata(
        env_meta=_env_meta(), render=False, render_offscreen=False, use_image_obs=False,
    )
    env.reset()
    for start in load_starts("mimicgen", "test")[:5]:
        env.reset_to({"states": np.asarray(start["state"])})
        assert np.array_equal(env.get_state()["states"], start["state"])
        assert not env.is_success()["task"]


class ZeroActionPolicy(BasePolicy):
    def __init__(self):
        self.reset_seeds = []

    def reset(self, sampler_seed=None):
        self.reset_seeds.append(sampler_seed)

    def predict_action(self, obs):
        return PolicyOutput(action=np.zeros((1, 7), dtype=np.float32), info=None)


def test_runner_resets_from_stored_states_with_settle_steps(dataset):
    cfg = MimicgenRunnerCfg(
        env_name="mimicgen", dataset_path=dataset, render_size=32, render_obs_key=VIEWS, num_demos_to_run=1,
        max_episode_steps=3, save_videos=False, save_trajectory=False,
        save_rrd=False, use_stored_model=False, settle_reset_steps=2, log_step_debug=False,
    )
    runner = MimicgenRunner(cfg, device=torch.device("cpu"))
    start = load_starts("mimicgen", "test")[0]
    options = {"init_state": {"states": np.asarray(start["state"])}}
    runner.env.reset(options=options)
    sim = runner._raw_robosuite_env_for_success_checks().sim
    assert np.array_equal(sim.get_state().flatten(), start["state"])

    policy = ZeroActionPolicy()
    out = runner.run(policy, options=options, sampler_seed=11)
    assert policy.reset_seeds == [11]
    assert out["task_success_traces"] == [[False, False, False]]


def test_image_wrapper_observations_match_its_space(dataset):
    from gymnasium.utils.env_checker import check_env
    from vera.env_runner.mimicgen_runner import MimicGenImageWrapper

    cfg = MimicgenRunnerCfg(
        env_name="mimicgen", dataset_path=dataset, render_size=32, render_obs_key=VIEWS, num_demos_to_run=1,
        max_episode_steps=3, save_videos=False, save_trajectory=False, save_rrd=False, use_stored_model=False,
    )
    assert cfg.log_step_debug is False
    env = MimicgenRunner(cfg, device=torch.device("cpu")).env.envs[0]
    while not isinstance(env, MimicGenImageWrapper):
        env = env.env
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(np.zeros(7, dtype=np.float32))
        assert env.observation_space.contains(obs)
    messages = [str(w.message) for w in record]
    assert not [m for m in messages if "obs returned" in m or "not within the observation space" in m], messages


class ServedZeroActions(ServedPolicy):
    def __init__(self):
        self.resets = []
        self.configured = []

    def infer(self, obs):
        return {"action": np.zeros((4, 7), dtype=np.float32)}

    def reset(self, reset_info):
        self.resets.append(dict(reset_info))

    def configure_runtime(self, **params):
        self.configured.append(dict(params))
        return dict(params)


@dataclasses.dataclass
class _Config(VeraServerConfig):
    planner: str = "dummy-planner"
    idm: str = "dummy-idm"
    tracker_built: str | None = "cotracker"
    sample_steps: int = 40
    n_action_steps: int = 8
    teacache: float | None = None


def _serve(policy):
    config = _Config(image_resolution=None, view_keys=VIEWS, view_widths=[], proprio_keys=[], needs_prompt=True,
                     context_frames=3, embodiment="mimicgen")
    return serve_in_thread(policy, config)


def test_client_runs_seeded_and_demo_starts(dataset, tmp_path):
    served = ServedZeroActions()
    address = _serve(served)
    seeded = tmp_path / "development.jsonl"
    common = ["--server", address, "--dataset", dataset, "--horizon", "2", "--render-size", "32", "--seed-base", "3"]
    mimicgen_eval.main(common + ["--starts", "development", "--out", str(seeded)])
    rows = [json.loads(line) for line in seeded.read_text().splitlines()]
    assert [r["start_id"] for r in rows] == [f"seed_{s}" for s in range(200000, 200050)]
    assert [r["sampler_seed"] for r in rows] == [3 + 1000 * i for i in range(50)]
    assert [m["sampler_seed"] for m in served.resets] == [r["sampler_seed"] for r in rows]
    # The client's default is the server's, 8, so there is nothing to give back at the end.
    assert served.configured == [{"n_action_steps": 8}]
    assert rows[0]["server"]["n_action_steps"] == 8 and rows[0]["config"]["context"]["steps"] == 2
    assert rows[0]["outcomes"] == {"mimicgen_task": {"success": False, "first_step": None}}
    assert rows[0]["trace"] == [0, 0] and rows[0]["config"]["client"]["dataset"] == "stack_d0_small.hdf5"

    demos = tmp_path / "demos.jsonl"
    mimicgen_eval.main(common + ["--demos", "demo_0", "--n-action-steps", "6", "--out", str(demos)])
    row = json.loads(demos.read_text())
    # Another value is set for the run, and the server gets its own value back at the end.
    assert served.configured == [{"n_action_steps": 8}, {"n_action_steps": 6}, {"n_action_steps": 8}]
    assert row["server"]["n_action_steps"] == 6
    assert (row["start_id"], row["start_index"], row["sampler_seed"]) == ("demo_0", 0, 3)
    assert row["config"]["context"] == {"steps": 2, "source": "demonstration"}

    with pytest.raises(SystemExit):
        mimicgen_eval.main(common + ["--demos", "demo_7", "--out", str(tmp_path / "missing.jsonl")])
