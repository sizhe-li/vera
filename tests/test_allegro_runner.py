"""AllegroRunner bookkeeping against scripted stand-ins for the Allegro environment.

A stand-in module provides make_env, get_default_q_cameras, register_resolvers and
load_hydra_cfg, and the env configs are small files written by the tests, so nothing is
simulated or rendered and the environment package is not needed.
tests/test_allegro_end_to_end.py runs the runner against the real environment.
"""
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import gymnasium as gym
import torch
from omegaconf import OmegaConf

from vera.env_runner import allegro_runner
from vera.env_runner.allegro_runner import AllegroRunner, AllegroRunnerCfg
from vera.policy.base_policy import BasePolicy, PolicyOutput

CAMERAS = ["camera_0", "camera_1", "camera_2"]
GOAL = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05]
ENV_MODULE = "allegro_env_stand_in"
# A stand-in for the installed environment package: a folder on sys.path with the files
# the runner looks up in it.
PACKAGE = "allegro_env_package_stand_in"
PACKAGE_CONFIG_FILES = {
    "clockwise": "allegro/config/eval_clockwise.yaml",
    "counterclockwise": "allegro/config/eval_counterclockwise.yaml",
}
PACKAGE_BLENDER_SCENARIO_FILE = "scenarios/blender.scenario.yaml"


class ScriptedAllegroEnv(gym.Env):
    """Stands in for the env that make_env returns.

    `ends` maps the env's step count since construction to the
    (terminated, truncated, info) that step returns; other steps continue.
    """

    def __init__(self, cfg, ends):
        self.cfg = cfg
        self.ends = ends
        self.n_obs_steps = int(cfg.env.n_obs_steps)
        self.action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(int(cfg.env.n_action_steps), 16)
        )
        self.all_camera_data = {name: {} for name in CAMERAS}
        codec = types.SimpleNamespace(
            q_a_indices=np.arange(16), q_u_indices=np.arange(16, 23)
        )
        self.env = types.SimpleNamespace(codec=codec)
        self.ops = types.SimpleNamespace(env_goal_threshold=float(cfg.env.goal_threshold))
        self.scenario = types.SimpleNamespace(
            cameras={
                name: types.SimpleNamespace(renderer_class="ExampleRenderer")
                for name in CAMERAS
            }
        )
        self.reset_seeds = []
        self.actions = []
        self.total_steps = 0
        self.q = np.zeros(23)

    def _observations(self):
        obs = {
            "q": self.q.copy(),
            "qv": np.zeros(46),
            "time": float(self.total_steps),
            "q_u_goal": np.array(GOAL),
        }
        for name in CAMERAS:
            obs[f"color_image_{name}"] = np.full((8, 8, 4), 100, dtype=np.uint8)
        return [obs] * self.n_obs_steps

    def reset(self, *, seed=None, q_initial=None, q_u_goal=None, q_cameras=None, **kwargs):
        self.reset_seeds.append(seed)
        rng = np.random.default_rng(seed)
        self.q = np.concatenate([rng.uniform(0.2, 0.4, 16), GOAL])
        return self._observations(), {"q_u_within_bounds": True}

    def step(self, action):
        assert action.shape == self.action_space.shape
        self.actions.append(np.array(action))
        self.total_steps += 1
        self.q[:16] = action[-1]
        terminated, truncated, info = self.ends.get(self.total_steps, (False, False, {}))
        info = {
            "time_limit_exceeded": False,
            "q_u_within_bounds": True,
            "has_reached_goal": False,
            **info,
        }
        return self._observations(), 0.0, terminated, truncated, info


class ConstantDeltaPolicy(BasePolicy):
    cfg = None
    device = torch.device("cpu")

    def __init__(self, delta=0.0):
        self.delta = delta
        self.observations = []

    def reset(self):
        self.observations.clear()

    def predict_action(self, obs):
        self.observations.append(obs)
        return PolicyOutput(
            action=np.full((obs.rgb.shape[0], 16), self.delta, dtype=np.float32),
            info=None,
        )


@pytest.fixture
def env_configs(tmp_path):
    """One stand-in env config per turn direction."""
    paths = {}
    for direction, threshold in (("clockwise", 0.05), ("counterclockwise", 0.07)):
        paths[direction] = tmp_path / f"{direction}.yaml"
        OmegaConf.save(
            OmegaConf.create({"env": {"n_obs_steps": 2, "n_action_steps": 4, "goal_threshold": threshold}}),
            paths[direction],
        )
    return {direction: str(path) for direction, path in paths.items()}


@pytest.fixture
def stand_in_package(tmp_path, monkeypatch):
    """Make the runner's defaults name a stand-in package; returns the package's folder."""
    root = tmp_path / "site" / PACKAGE
    for direction, name in PACKAGE_CONFIG_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create({"env": {"n_obs_steps": 2, "n_action_steps": 4, "goal_threshold": 0.06}}),
            path,
        )
    (root / PACKAGE_BLENDER_SCENARIO_FILE).parent.mkdir(parents=True)
    (root / PACKAGE_BLENDER_SCENARIO_FILE).write_text("cameras: {}\n")
    (root / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(root.parent))
    monkeypatch.setattr(allegro_runner, "DEFAULT_ENV_PACKAGE", PACKAGE)
    monkeypatch.setattr(allegro_runner, "DEFAULT_ENV_MODULES", (PACKAGE,))
    monkeypatch.setattr(allegro_runner, "DEFAULT_ENV_CONFIG_FILES", PACKAGE_CONFIG_FILES)
    monkeypatch.setattr(allegro_runner, "DEFAULT_BLENDER_SCENARIO_FILE", PACKAGE_BLENDER_SCENARIO_FILE)
    monkeypatch.setattr(allegro_runner, "DEFAULT_BLENDER_RENDERER", f"{PACKAGE}:Renderer")
    monkeypatch.delenv(allegro_runner.ENV_MODULES_VARIABLE, raising=False)
    monkeypatch.delenv(allegro_runner.ENV_CONFIGS_VARIABLE, raising=False)
    yield root
    sys.modules.pop(PACKAGE, None)


@pytest.fixture
def make_runner(monkeypatch, env_configs):
    """Build a runner whose envs follow `scripts`, in the order they are made.

    The first env made is the prototype that setup_env inspects; it gets no
    script. `loaded` lists the env config files in the order they were loaded.
    With `packaged` the runner gets no environment settings and the stand-in
    package (fixture stand_in_package) provides the environment.
    """

    def make(scripts=(), packaged=False, **cfg_kwargs):
        queue = [{}] + list(scripts)
        envs, loaded = [], []

        def make_env(cfg):
            envs.append(ScriptedAllegroEnv(cfg, queue.pop(0) if queue else {}))
            return envs[-1]

        def load_hydra_cfg(path):
            loaded.append(str(path))
            return OmegaConf.load(path)

        if packaged:
            module = importlib.import_module(PACKAGE)
            settings = {}
        else:
            module = types.ModuleType(ENV_MODULE)
            monkeypatch.setitem(sys.modules, ENV_MODULE, module)
            settings = {"env_modules": [ENV_MODULE], "env_configs": env_configs}
        module.make_env = make_env
        module.load_hydra_cfg = load_hydra_cfg
        module.register_resolvers = lambda: None
        module.get_default_q_cameras = dict
        monkeypatch.setenv("DISPLAY", ":0")
        cfg = AllegroRunnerCfg(
            env_name="allegro",
            save_videos=False,
            save_trajectory=False,
            save_rrd=False,
            log_step_debug=False,
            **{**settings, **cfg_kwargs},
        )
        return AllegroRunner(cfg, device=torch.device("cpu")), envs, loaded

    return make


def test_success_is_latched_before_the_vector_env_resets(make_runner):
    # Env 0 reaches the goal at its step 2. The vector env then resets it,
    # and the next episode leaves the bounds at step 3: not counted.
    goal_then_out = {
        2: (True, False, {"has_reached_goal": True}),
        3: (True, False, {"q_u_within_bounds": False}),
    }
    runner, envs, _ = make_runner([goal_then_out, {}], num_envs=2, max_episode_steps=4)
    results = runner.run(ConstantDeltaPolicy(), seeds=[11, 12])

    assert results["env_successes"].tolist() == [True, False]
    assert results["end_reasons"] == ["goal", "timeout"]
    assert results["first_success_steps"] == [2, None]
    assert results["episode_steps"].tolist() == [2, 4]
    assert results["seeds"] == [11, 12]
    assert [env.reset_seeds[0] for env in envs[1:]] == [11, 12]
    assert results["goal_threshold"] == envs[1].cfg.env.goal_threshold
    assert results["rgb_renderer"] == "ExampleRenderer"
    assert "relaxed_successes" not in results


def test_end_reasons(make_runner):
    scripts = [
        {1: (True, False, {"q_u_within_bounds": False})},
        # DrakeGymEnv truncates when the simulator raises.
        {2: (False, True, {})},
        {},
    ]
    runner, _, _ = make_runner(scripts, num_envs=3, max_episode_steps=3)
    results = runner.run(ConstantDeltaPolicy())

    assert results["end_reasons"] == ["out_of_bounds", "sim_error", "timeout"]
    assert results["env_successes"].tolist() == [False, False, False]
    assert results["episode_steps"].tolist() == [1, 2, 3]
    assert results["seeds"] == [0, 1, 2]


def test_run_episode_reports_the_first_termination(make_runner):
    # Envs are made in order: prototype, the vector env for run(), then the
    # env of the requested direction.
    runner, envs, _ = make_runner([{}, {3: (True, False, {"has_reached_goal": True})}])
    result = runner.run_episode(
        ConstantDeltaPolicy(), seed=41, horizon=10, direction="clockwise"
    )

    assert {key: result[key] for key in ("seed", "success", "first_success_step", "end_reason", "steps")} == {
        "seed": 41,
        "success": True,
        "first_success_step": 3,
        "end_reason": "goal",
        "steps": 3,
    }
    assert envs[-1].reset_seeds == [41]
    assert len(result["start"]["q_a"]) == 16
    assert result["start"]["q_u"] == GOAL
    assert result["goal"] == {"q_u": GOAL}
    assert result["goal_threshold"] == envs[-1].cfg.env.goal_threshold
    assert result["rgb_renderer"] == "ExampleRenderer"
    assert result["seconds"] >= 0.0


def test_run_episode_timeout_and_direction(make_runner, env_configs):
    runner, envs, loaded = make_runner()
    result = runner.run_episode(
        ConstantDeltaPolicy(), seed=1, horizon=2, direction="counterclockwise"
    )

    assert (result["success"], result["end_reason"], result["steps"]) == (False, "timeout", 2)
    assert result["first_success_step"] is None
    assert Path(loaded[-1]) == Path(env_configs["counterclockwise"]).resolve()
    assert result["goal_threshold"] == 0.07
    with pytest.raises(KeyError, match="--env-config"):
        runner.run_episode(ConstantDeltaPolicy(), seed=1, horizon=2, direction="sideways")


class SeedRecordingPolicy(ConstantDeltaPolicy):
    def __init__(self):
        super().__init__()
        self.sampler_seeds = []

    def reset(self, sampler_seed=None):
        super().reset()
        self.sampler_seeds.append(sampler_seed)


def test_run_episode_passes_the_sampler_seed_to_the_policy(make_runner):
    runner, _, _ = make_runner()
    policy = SeedRecordingPolicy()
    runner.run_episode(policy, seed=5, horizon=1, direction="clockwise", sampler_seed=2002)
    runner.run_episode(policy, seed=5, horizon=1, direction="clockwise")
    assert policy.sampler_seeds == [2002, None]


def test_policy_sees_three_named_views_and_holds_one_target_per_step(make_runner):
    runner, envs, _ = make_runner(action_scale=2.0, q_a_ref_obs_alpha=1.0)
    policy = ConstantDeltaPolicy(delta=0.01)
    runner.run_episode(policy, seed=4, horizon=1, direction="clockwise")

    obs = policy.observations[0]
    assert obs.rgb.shape == (1, 128, 384, 3)
    assert obs.view_keys == CAMERAS
    assert obs.view_widths == [128, 128, 128]
    assert obs.q_robot.shape == (1, 16)
    start_q_a = np.random.default_rng(4).uniform(0.2, 0.4, 16)
    targets_per_step = int(envs[-1].cfg.env.n_action_steps)
    np.testing.assert_allclose(
        envs[-1].actions[0], np.tile(start_q_a + 2.0 * 0.01, (targets_per_step, 1)), atol=1e-6
    )


def test_blender_rgb_needs_its_scenario_renderer_and_a_reachable_server(make_runner, tmp_path):
    with pytest.raises(ValueError, match="blender_scenario_path"):
        make_runner(blender_base_url="http://127.0.0.1:9")
    scenario = tmp_path / "blender.scenario.yaml"
    scenario.write_text("cameras: {}\n")
    runner, _, _ = make_runner(
        blender_base_url="http://127.0.0.1:9",
        blender_scenario_path=str(scenario),
        blender_renderer="allegro_env_stand_in:Renderer",
    )
    assert runner.rgb_renderer == "blender"
    with pytest.raises(RuntimeError, match="No Blender server"):
        runner.run_episode(ConstantDeltaPolicy(), seed=0, horizon=1, direction="clockwise")


def test_the_environment_package_is_the_default(make_runner, stand_in_package):
    runner, envs, loaded = make_runner(packaged=True)
    packaged = {direction: str(stand_in_package / name) for direction, name in PACKAGE_CONFIG_FILES.items()}
    assert runner.env_configs == packaged
    for direction in ("clockwise", "counterclockwise"):
        result = runner.run_episode(ConstantDeltaPolicy(), seed=3, horizon=1, direction=direction)
        assert (result["end_reason"], result["goal_threshold"]) == ("timeout", 0.06)
        assert Path(loaded[-1]) == Path(packaged[direction]).resolve()


def test_a_given_env_config_replaces_the_packaged_one(make_runner, stand_in_package, env_configs, monkeypatch):
    runner, _, loaded = make_runner(packaged=True, env_configs={"clockwise": env_configs["clockwise"]})
    assert runner.env_configs == {
        "clockwise": env_configs["clockwise"],
        "counterclockwise": str(stand_in_package / PACKAGE_CONFIG_FILES["counterclockwise"]),
    }
    assert Path(loaded[0]) == Path(env_configs["clockwise"]).resolve()
    monkeypatch.setenv(allegro_runner.ENV_CONFIGS_VARIABLE, f"counterclockwise={env_configs['counterclockwise']}")
    runner, _, _ = make_runner(packaged=True)
    assert runner.env_configs["counterclockwise"] == env_configs["counterclockwise"]
    assert runner.env_configs["clockwise"] == str(stand_in_package / PACKAGE_CONFIG_FILES["clockwise"])


def test_blender_rgb_defaults_to_the_packaged_scenario_and_renderer(make_runner, stand_in_package):
    runner, _, _ = make_runner(packaged=True, blender_base_url="http://127.0.0.1:9")
    assert runner.rgb_renderer == "blender"
    assert runner.effective_blender_scenario_path == (stand_in_package / PACKAGE_BLENDER_SCENARIO_FILE).resolve()
    assert runner.blender_renderer == f"{PACKAGE}:Renderer"


def test_other_modules_get_no_packaged_files(make_runner, stand_in_package, env_configs):
    only_clockwise = {"clockwise": env_configs["clockwise"]}
    runner, _, _ = make_runner(env_configs=only_clockwise)
    assert runner.env_configs == only_clockwise
    with pytest.raises(KeyError, match="--env-config"):
        runner.run_episode(ConstantDeltaPolicy(), seed=1, horizon=1, direction="counterclockwise")
    with pytest.raises(ValueError, match="blender_scenario_path"):
        make_runner(blender_base_url="http://127.0.0.1:9")


def test_a_missing_environment_package_is_named(monkeypatch):
    monkeypatch.delenv(allegro_runner.ENV_MODULES_VARIABLE, raising=False)
    monkeypatch.setattr(allegro_runner, "DEFAULT_ENV_PACKAGE", "allegro_env_not_installed")
    monkeypatch.setattr(allegro_runner, "DEFAULT_ENV_MODULES", ("allegro_env_not_installed.env",))
    with pytest.raises(RuntimeError, match="pip install -e ./allegro_env"):
        AllegroRunner(AllegroRunnerCfg(env_name="allegro"), device=torch.device("cpu"))
    assert allegro_runner._packaged_env_configs() == {}
    # A module named by the user that is missing is reported as it is.
    with pytest.raises(ModuleNotFoundError, match="allegro_env_not_installed"):
        AllegroRunner(
            AllegroRunnerCfg(env_name="allegro", env_modules=["allegro_env_not_installed.other"]),
            device=torch.device("cpu"),
        )


def test_the_environment_variables_name_modules_and_configs(monkeypatch, env_configs):
    monkeypatch.setenv(allegro_runner.ENV_MODULES_VARIABLE, " a.b , c ")
    assert allegro_runner._env_module_names(None) == ["a.b", "c"]
    assert allegro_runner._env_module_names(["d"]) == ["d"]
    monkeypatch.delenv(allegro_runner.ENV_MODULES_VARIABLE)
    assert allegro_runner._env_module_names(None) == list(allegro_runner.DEFAULT_ENV_MODULES)
    monkeypatch.setenv(allegro_runner.ENV_CONFIGS_VARIABLE, f"clockwise={env_configs['clockwise']}")
    assert allegro_runner._env_configs(None) == {"clockwise": env_configs["clockwise"]}
    monkeypatch.setenv(allegro_runner.ENV_CONFIGS_VARIABLE, env_configs["clockwise"])
    with pytest.raises(ValueError, match="DIRECTION=PATH"):
        allegro_runner._env_configs(None)
