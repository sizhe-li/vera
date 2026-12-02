"""Allegro hand cube rotation runner (docs/ALLEGRO.md).

The Allegro-Sim environment is the separately installed package in allegro_env/
(pip install -e ./allegro_env). With it installed the runner needs no settings: it takes
make_env, get_default_q_cameras, register_resolvers and load_hydra_cfg from the package's
modules and uses the package's env config of each turn direction. The package is loaded by
name when a runner is built, not when vera is imported.

AllegroRunnerCfg.env_modules or VERA_ALLEGRO_ENV_MODULES (comma-separated) name other
modules, and AllegroRunnerCfg.env_configs or VERA_ALLEGRO_ENV_CONFIGS
("clockwise=PATH,counterclockwise=PATH") other config files. The packaged configs are the
defaults only with the packaged modules.
"""
import copy
import importlib
import importlib.resources
import itertools
import json
import os
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import gymnasium as gym
import mediapy as media
import numpy as np
import torch
import tqdm
from vera.env_runner.base_runner import BaseRunner, BaseRunnerCfg, rr
from vera.env_runner.results import RunResults, format_run_results  # noqa: F401
from vera.policy.base_policy import BasePolicy, PolicyObservation, PolicyOutput
from vera.utils.print_utils import cyan
from vera.env_runner.drake_scenario_utils import maybe_make_scaled_camera_scenario
from vera.env_runner.allegro_blender import (
    RenderObsKey,
    _camera_names_from_render_obs_key,
    _color_image_key,
    _normalize_base_urls,
    rerender_rgbs_in_blender,
)
from PIL import Image


ENV_MODULES_VARIABLE = "VERA_ALLEGRO_ENV_MODULES"
ENV_CONFIGS_VARIABLE = "VERA_ALLEGRO_ENV_CONFIGS"
_ENV_FUNCTIONS = ("make_env", "get_default_q_cameras", "register_resolvers", "load_hydra_cfg")
_SEE_DOCS = "see docs/ALLEGRO.md"

# The environment package in allegro_env/: the modules that provide _ENV_FUNCTIONS, and its
# files, as paths inside DEFAULT_ENV_PACKAGE.
DEFAULT_ENV_PACKAGE = "neural_jacobian_release"
DEFAULT_ENV_MODULES = (
    "neural_jacobian_release.allegro.env",
    "neural_jacobian_release.common.config",
)
DEFAULT_ENV_CONFIG_FILES = {
    "clockwise": "allegro/config/eval_clockwise.yaml",
    "counterclockwise": "allegro/config/eval_counterclockwise.yaml",
}
DEFAULT_BLENDER_SCENARIO_FILE = "scenarios/allegro_hand_and_box_3cam_blender.scenario.yaml"
DEFAULT_BLENDER_RENDERER = "neural_jacobian_release.common.scenario_renderer:ScenarioRenderer"

_BLENDER_URL_COUNTER = itertools.count()
_DEFAULT_ALLEGRO_CAMERA_ORDER = ["camera_0", "camera_1", "camera_2"]
_DEFAULT_ALLEGRO_RENDER_SIZE = 128


def _env_module_names(modules: list[str] | None) -> list[str]:
    """The argument, else VERA_ALLEGRO_ENV_MODULES, else the environment package's modules."""
    names = list(modules or []) or [
        name.strip() for name in os.environ.get(ENV_MODULES_VARIABLE, "").split(",") if name.strip()
    ]
    return names or list(DEFAULT_ENV_MODULES)


def _env_functions(names: list[str]) -> types.SimpleNamespace:
    """make_env and the other entry points, from the modules `names`."""
    try:
        loaded = [importlib.import_module(name) for name in names]
    except ModuleNotFoundError as error:
        if names == list(DEFAULT_ENV_MODULES) and error.name == DEFAULT_ENV_PACKAGE:
            raise RuntimeError(
                "The Allegro-Sim environment package is not installed: run "
                "`pip install -e ./allegro_env` from the repository root, or name another "
                f"environment's modules in {ENV_MODULES_VARIABLE} (or AllegroRunnerCfg.env_modules); "
                f"{_SEE_DOCS}."
            ) from error
        raise
    found = {}
    for function in _ENV_FUNCTIONS:
        module = next((module for module in loaded if hasattr(module, function)), None)
        if module is None:
            raise RuntimeError(f"None of the modules {names} provides {function}; {_SEE_DOCS}.")
        found[function] = getattr(module, function)
    return types.SimpleNamespace(**found)


def _packaged_file(name: str) -> str | None:
    """Path of a file of the environment package, or None when the package does not have it."""
    try:
        root = importlib.resources.files(DEFAULT_ENV_PACKAGE)
    except ModuleNotFoundError:
        return None
    path = Path(str(root.joinpath(*name.split("/"))))
    return str(path) if path.is_file() else None


def _packaged_env_configs() -> dict[str, str]:
    """The environment package's env config file per turn direction."""
    paths = {direction: _packaged_file(name) for direction, name in DEFAULT_ENV_CONFIG_FILES.items()}
    return {direction: path for direction, path in paths.items() if path}


def _env_configs(configs: dict[str, str] | None) -> dict[str, str]:
    """Env config file per turn direction, from the argument or VERA_ALLEGRO_ENV_CONFIGS."""
    if configs:
        return dict(configs)
    out = {}
    for item in os.environ.get(ENV_CONFIGS_VARIABLE, "").split(","):
        if item.strip():
            direction, sep, path = item.partition("=")
            if not sep:
                raise ValueError(f"{ENV_CONFIGS_VARIABLE} entries are DIRECTION=PATH, got {item!r}")
            out[direction.strip()] = path.strip()
    return out


def _existing_file(path: str, setting: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"{setting}: {path} is not a file")
    return resolved.resolve()


def _renderer_name(scenario: Any) -> str:
    names = []
    for camera in scenario.cameras.values():
        renderer = camera.renderer_class
        if not isinstance(renderer, str):
            renderer = type(renderer).__name__.removesuffix("Params")
        if renderer and renderer not in names:
            names.append(renderer)
    return ",".join(names)


def _coerce_rgb_channels(value: Any) -> np.ndarray:
    frame = np.asarray(value)
    if frame.ndim == 4 and frame.shape[-1] == 4:
        return frame[..., :3]
    if frame.ndim == 3 and frame.shape[-1] == 4:
        return frame[..., :3]
    if frame.ndim >= 3 and frame.shape[-1] == 1:
        return np.repeat(frame, 3, axis=-1)
    return frame


def _canonicalize_render_obs_key(
    render_obs_key: RenderObsKey | None,
    camera_names: list[str],
) -> RenderObsKey:
    if render_obs_key is None:
        ordered_camera_names = [
            camera_name
            for camera_name in _DEFAULT_ALLEGRO_CAMERA_ORDER
            if camera_name in camera_names
        ]
        ordered_camera_names.extend(
            camera_name
            for camera_name in camera_names
            if camera_name not in ordered_camera_names
        )
        return [_color_image_key(camera_name) for camera_name in ordered_camera_names]

    keys = [render_obs_key] if isinstance(render_obs_key, str) else list(render_obs_key)
    resolved: list[str] = []
    for key in keys:
        if key in camera_names:
            resolved.append(_color_image_key(key))
            continue
        resolved.append(key)
    if isinstance(render_obs_key, str):
        return resolved[0]
    return resolved


def _resolve_render_obs(
    obs: dict[str, Any],
    render_obs_key: RenderObsKey,
    *,
    fallback_image_keys: Optional[list[str]] = None,
) -> np.ndarray:
    keys = [render_obs_key] if isinstance(render_obs_key, str) else list(render_obs_key)
    if not keys:
        raise ValueError("render_obs_key list must contain at least one image key")

    if len(keys) == 1:
        key = keys[0]
        if key not in obs:
            if fallback_image_keys:
                fallback_key = fallback_image_keys[0]
                if fallback_key in obs:
                    key = fallback_key
                else:
                    raise KeyError(f"Fallback image key not found: {fallback_key}")
            else:
                raise KeyError(f"Render observation key not found: {key}")
        value = _coerce_rgb_channels(obs[key])
        if value.ndim == 4 and value.shape[0] == 1:
            value = value[0]
        return np.asarray(value).copy()

    frames = []
    for key in keys:
        if key not in obs:
            raise KeyError(
                f"Render observation key not found for multiview path: {key}"
            )
        value = _coerce_rgb_channels(obs[key])
        if value.ndim == 4 and value.shape[0] == 1:
            value = value[0]
        frames.append(np.asarray(value))

    heights = {int(frame.shape[-3]) for frame in frames}
    channels = {int(frame.shape[-1]) for frame in frames}
    if len(heights) != 1 or len(channels) != 1:
        raise ValueError(
            "All multiview render observations must share the same height and channel count"
        )

    concat_axis = 2 if frames[0].ndim == 4 else 1
    return np.concatenate(frames, axis=concat_axis).copy()


def _rgb_resize_resample() -> int:
    resampling = getattr(Image, "Resampling", None)
    if resampling is not None:
        return int(resampling.BICUBIC)
    return int(getattr(Image, "BICUBIC"))


def _resize_rgb_frame(
    value: Any,
    *,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    frame = _coerce_rgb_channels(value)
    if frame.ndim == 4:
        resized = [
            _resize_rgb_frame(
                batch_frame,
                target_height=target_height,
                target_width=target_width,
            )
            for batch_frame in frame
        ]
        return np.stack(resized, axis=0)

    frame_uint8 = np.asarray(frame)
    if frame_uint8.dtype != np.uint8:
        frame_uint8 = frame_uint8.astype(np.float32)
        if frame_uint8.size and float(np.max(frame_uint8)) <= 1.0:
            frame_uint8 = frame_uint8 * 255.0
        frame_uint8 = frame_uint8.clip(0, 255).astype(np.uint8)
    if frame_uint8.shape[:2] == (target_height, target_width):
        return frame_uint8.copy()
    return np.asarray(
        Image.fromarray(frame_uint8).resize(
            (target_width, target_height),
            _rgb_resize_resample(),
        )
    )


def _resize_selected_rgb_observations(
    obs: dict[str, Any],
    *,
    render_obs_key: RenderObsKey,
    render_size: int,
) -> dict[str, Any]:
    target_keys = (
        [render_obs_key] if isinstance(render_obs_key, str) else list(render_obs_key)
    )
    resized_obs = dict(obs)
    for key in target_keys:
        if key not in resized_obs:
            raise KeyError(f"Render observation key not found for resize: {key}")
        resized_obs[key] = _resize_rgb_frame(
            resized_obs[key],
            target_height=render_size,
            target_width=render_size,
        )
    return resized_obs


@dataclass
class AllegroRunnerCfg(BaseRunnerCfg):
    env_name: Literal["allegro"]

    # The environment's modules, and its env config file per turn direction (see the
    # module docstring). None reads VERA_ALLEGRO_ENV_MODULES and VERA_ALLEGRO_ENV_CONFIGS,
    # and without them uses the environment package. run() uses the config of `direction`.
    env_modules: list[str] | None = None
    env_configs: dict[str, str] | None = None
    direction: str = "clockwise"
    # A scenario file that replaces the env config's scenario; None keeps it.
    drake_scenario_path: str | None = None
    # The training RGB was rendered in Blender. With a Blender server URL set, the
    # policy's views are re-rendered from each observation's plant state, with the
    # Blender variant of the scenario (a file) and the environment's renderer
    # ("module:attribute"). None uses the environment package's; other modules have no
    # default. Without a URL the policy sees the env scenario's own renderer. Results
    # record which.
    blender_scenario_path: str | None = None
    blender_renderer: str | None = None
    use_blender_rgb: bool = True
    render_obs_key: RenderObsKey | None = None
    render_size: int = _DEFAULT_ALLEGRO_RENDER_SIZE
    blender_base_url: str | None = None
    blender_base_urls: list[str] | None = None
    scale_blender_scenario_to_render_size: bool = False
    scaled_blender_scenario_output_dir: str | None = None

    num_envs: int = 1
    seed: int = 0
    max_episode_steps: int = 20
    env_n_action_steps: int | None = None
    env_n_obs_steps: int | None = None
    n_repeat: int = 1
    action_scale: float = 1.0

    output_dir: str = "outputs/allegro_eval"
    save_videos: bool = True
    save_trajectory: bool = True
    save_rrd: bool = True
    video_fps: int = 10

    visualize: bool = False
    add_logger: bool = False

    # The motion policy emits joint-space deltas; the runner integrates them
    # against a persistent filtered joint reference before sending absolute
    # targets. The live observed state is still exposed to the policy.
    action_mode: Literal["velocity", "absolute"] = "velocity"
    dt: float = 0.1
    log_step_debug: bool = False
    q_a_ref_update_every: int = 1
    q_a_ref_obs_alpha: float = 0.2
    q_a_ref_target_alpha: float = 1.0

    q_cameras: dict[str, list[float]] | None = None
    q_initial: list[float] | None = None
    q_u_goal: list[float] | None = None

    # Replaces env.goal_threshold of the env config. Success is 0.5 x rotation
    # error (rad) + 0.5 x position error (m) below it; the threshold used is
    # reported with every result.
    env_goal_threshold: float | None = None

    def resolved_blender_base_urls(self) -> list[str]:
        if not (self.blender_base_url or self.blender_base_urls):
            return []
        return _normalize_base_urls(
            base_url=self.blender_base_url,
            base_urls=self.blender_base_urls,
        )


def _normalize_obs_for_policy(
    obs: dict[str, Any], shape_meta: dict[str, Any]
) -> dict[str, Any]:
    out = {}
    for key, spec in shape_meta["obs"].items():
        if key not in obs:
            continue
        value = np.asarray(obs[key])
        if spec.get("type") == "rgb":
            value = _coerce_rgb_channels(value)
            if value.dtype == np.uint8:
                value = value.astype(np.float32) / 255.0
            else:
                value = value.astype(np.float32)
                if value.size and float(np.max(value)) > 1.0:
                    value = value / 255.0
        else:
            value = value.astype(np.float32)
        out[key] = value
    return out


def _end_reason(info: dict[str, Any], *, truncated: bool, horizon_reached: bool) -> str:
    if info.get("has_reached_goal", False):
        return "goal"
    if not info.get("q_u_within_bounds", True):
        return "out_of_bounds"
    if truncated and not horizon_reached:
        # DrakeGymEnv truncates an episode when the simulator raises.
        return "sim_error"
    return "timeout"


def _with_final_observations(
    obs: dict[str, np.ndarray], info: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Batched obs with each env that just finished showing its last observation."""
    finished = info.get("_final_observation")
    if finished is None or not np.any(finished):
        return obs
    out = {key: np.array(value, copy=True) for key, value in obs.items()}
    for index in np.flatnonzero(finished):
        for key, value in info["final_observation"][index].items():
            out[key][index] = value
    return out


class AllegroImageWrapper(gym.Env):
    def __init__(
        self,
        env,
        *,
        shape_meta: dict[str, Any],
        render_obs_key: RenderObsKey,
        blender_scenario_path: Path | None,
        blender_renderer: str | None = None,
        use_blender_rgb: bool = True,
        render_size: int = _DEFAULT_ALLEGRO_RENDER_SIZE,
        blender_base_url: str | None = None,
        blender_base_urls: list[str] | None = None,
    ):
        super().__init__()
        self.env = env
        self.shape_meta = shape_meta
        self.render_obs_key = render_obs_key
        self.blender_scenario_path = blender_scenario_path
        self.blender_renderer = blender_renderer
        self.use_blender_rgb = use_blender_rgb
        self.render_size = int(render_size)
        self.blender_base_url = blender_base_url
        self.blender_base_urls = blender_base_urls
        self.render_cache = None
        self.latest_raw_obs = None
        self._render_url_counter = 0
        self.latest_observation_timing: dict[str, float] = {}
        self.latest_timing: dict[str, float] = {}

        self.action_space = env.action_space
        observation_space = gym.spaces.Dict()
        for key, value in shape_meta["obs"].items():
            shape = tuple(int(x) for x in value["shape"])
            low, high = (0, 1) if value.get("type") == "rgb" else (-np.inf, np.inf)
            observation_space[key] = gym.spaces.Box(
                low=low,
                high=high,
                shape=shape,
                dtype=np.float32,
            )
        self.observation_space = observation_space

    def _next_render_url_index(self) -> int:
        self._render_url_counter += 1
        return next(_BLENDER_URL_COUNTER)

    def get_observation(self, raw_obs_list=None) -> dict[str, Any]:
        if raw_obs_list is None:
            raise ValueError("raw_obs_list must be provided for AllegroImageWrapper.")
        raw_obs = raw_obs_list[-1] if isinstance(raw_obs_list, list) else raw_obs_list
        self.latest_raw_obs = raw_obs

        observation_t0 = time.perf_counter()
        display_obs = raw_obs
        blender_rerender_s = 0.0
        if self.use_blender_rgb:
            rerender_t0 = time.perf_counter()
            display_obs = rerender_rgbs_in_blender(
                raw_obs,
                render_obs_key=self.render_obs_key,
                scenario_path=self.blender_scenario_path,
                renderer=self.blender_renderer,
                base_url=self.blender_base_url,
                base_urls=self.blender_base_urls,
                url_index=self._next_render_url_index(),
            )
            blender_rerender_s = time.perf_counter() - rerender_t0
        resize_t0 = time.perf_counter()
        display_obs = _resize_selected_rgb_observations(
            display_obs,
            render_obs_key=self.render_obs_key,
            render_size=self.render_size,
        )
        resize_s = time.perf_counter() - resize_t0

        normalize_t0 = time.perf_counter()
        self.render_cache = _resolve_render_obs(display_obs, self.render_obs_key)
        normalized_obs = _normalize_obs_for_policy(display_obs, self.shape_meta)
        normalize_s = time.perf_counter() - normalize_t0
        self.latest_observation_timing = {
            "blender_rerender_s": float(blender_rerender_s),
            "resize_s": float(resize_s),
            "normalize_s": float(normalize_s),
            "observation_total_s": float(time.perf_counter() - observation_t0),
        }
        return normalized_obs

    def reset(self, seed=None, options=None):
        kwargs = dict(options or {})
        reset_t0 = time.perf_counter()
        raw_reset_t0 = time.perf_counter()
        obs_list, info = self.env.reset(seed=seed, **kwargs)
        raw_env_reset_s = time.perf_counter() - raw_reset_t0
        obs = self.get_observation(obs_list)
        self.latest_timing = {
            "raw_env_reset_s": float(raw_env_reset_s),
            **self.latest_observation_timing,
            "wrapper_reset_total_s": float(time.perf_counter() - reset_t0),
        }
        return obs, info

    def step(self, action):
        action_np = np.asarray(action)
        step_t0 = time.perf_counter()
        raw_step_t0 = time.perf_counter()
        obs_list, reward, terminated, truncated, info = self.env.step(action_np)
        raw_env_step_s = time.perf_counter() - raw_step_t0
        obs = self.get_observation(obs_list)
        self.latest_timing = {
            "raw_env_step_s": float(raw_env_step_s),
            **self.latest_observation_timing,
            "wrapper_step_total_s": float(time.perf_counter() - step_t0),
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_cache is None:
            raise RuntimeError("Must call reset or step before render().")
        return np.asarray(self.render_cache).copy()

    def close(self):
        close_fn = getattr(self.env, "close", None)
        if callable(close_fn):
            close_fn()


class AllegroRunner(BaseRunner):
    cfg: AllegroRunnerCfg

    def __init__(
        self,
        cfg: AllegroRunnerCfg,
        device: Optional[torch.device] = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        super().__init__(cfg, device)

    @staticmethod
    def _flatten_info_values(value: Any) -> list[Any]:
        if isinstance(value, np.ndarray):
            return [
                item
                for element in np.asarray(value, dtype=object).reshape(-1).tolist()
                for item in AllegroRunner._flatten_info_values(element)
            ]
        if isinstance(value, (list, tuple)):
            return [item for element in value for item in AllegroRunner._flatten_info_values(element)]
        return [value]

    @classmethod
    def _extract_info_field_values(cls, info: Any, key: str) -> list[Any]:
        if not isinstance(info, dict):
            return []
        direct_values = cls._flatten_info_values(info.get(key))
        if direct_values:
            return direct_values
        final_info = info.get("final_info")
        extracted: list[Any] = []
        for item in cls._flatten_info_values(final_info):
            if isinstance(item, dict) and key in item:
                extracted.extend(cls._flatten_info_values(item.get(key)))
        return extracted

    @staticmethod
    def _format_compact_value(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        return value

    @classmethod
    def _format_info_field(cls, info: Any, key: str) -> str:
        values = cls._extract_info_field_values(info, key)
        if not values:
            return "n/a"
        compact = [cls._format_compact_value(value) for value in values]
        if len(compact) == 1:
            return str(compact[0])
        return str(compact)

    @classmethod
    def _rollout_status_line(
        cls,
        *,
        step_index: int | None,
        reward: np.ndarray | None,
        terminated: np.ndarray | None,
        truncated: np.ndarray | None,
        info: Any,
    ) -> str:
        reward_text = "n/a" if reward is None else str(np.asarray(reward).tolist())
        terminated_text = (
            "n/a" if terminated is None else str(np.asarray(terminated, dtype=bool).tolist())
        )
        truncated_text = (
            "n/a" if truncated is None else str(np.asarray(truncated, dtype=bool).tolist())
        )
        if terminated is None or truncated is None:
            done_text = "n/a"
        else:
            done_text = str(
                np.logical_or(
                    np.asarray(terminated, dtype=bool),
                    np.asarray(truncated, dtype=bool),
                ).tolist()
            )
        return (
            f"step={step_index} reward={reward_text} done={done_text} "
            f"terminated={terminated_text} truncated={truncated_text} "
            f"goal={cls._format_info_field(info, 'has_reached_goal')} "
            f"bounds={cls._format_info_field(info, 'q_u_within_bounds')} "
            f"timeout={cls._format_info_field(info, 'time_limit_exceeded')}"
        )

    @staticmethod
    def _unwrap_env_attr(env: Any, attr_name: str) -> Any:
        current = env
        while current is not None:
            if hasattr(current, attr_name):
                return getattr(current, attr_name)
            current = getattr(current, "env", None)
        return None

    def _latest_env_timing_summary(self) -> dict[str, float]:
        if not hasattr(self, "env") or not hasattr(self.env, "envs"):
            return {}
        timing_keys = [
            "raw_env_step_s",
            "blender_rerender_s",
            "resize_s",
            "normalize_s",
            "observation_total_s",
            "wrapper_step_total_s",
        ]
        collected: dict[str, list[float]] = {key: [] for key in timing_keys}
        for env in self.env.envs:
            latest_timing = self._unwrap_env_attr(env, "latest_timing")
            if not isinstance(latest_timing, dict):
                continue
            for key in timing_keys:
                value = latest_timing.get(key)
                if value is None:
                    continue
                collected[key].append(float(value))
        return {
            key: float(np.mean(values))
            for key, values in collected.items()
            if values
        }

    def _resolved_q_cameras(self) -> dict[str, np.ndarray]:
        if self.cfg.q_cameras is None:
            return self._env.get_default_q_cameras()
        return {
            key: np.asarray(value, dtype=np.float64)
            for key, value in self.cfg.q_cameras.items()
        }

    def _infer_shape_meta(
        self,
        sample_obs: dict[str, Any],
        *,
        action_space: gym.Space,
    ) -> dict[str, Any]:
        obs_shapes = {}
        for key, value in sample_obs.items():
            arr = np.asarray(value)
            if key.startswith("color_image_"):
                arr = _coerce_rgb_channels(arr)
                obs_type = "rgb"
            else:
                obs_type = "low_dim"
            obs_shapes[key] = {
                "shape": list(arr.shape),
                "type": obs_type,
            }
        action_shape = list(getattr(action_space, "shape", ()))
        return {"obs": obs_shapes, "action": {"shape": action_shape}}

    def _load_env_cfg(self, direction: str):
        if direction not in self.env_configs:
            raise KeyError(
                f"No env config for direction {direction!r} (have {sorted(self.env_configs)}). "
                f"Pass the environment's config for it: AllegroRunnerCfg.env_configs="
                f"{{{direction!r}: PATH}}, --env-config PATH of vera.eval.allegro, or "
                f"{ENV_CONFIGS_VARIABLE}={direction}=PATH; {_SEE_DOCS}."
            )
        env_cfg = self._env.load_hydra_cfg(
            path=_existing_file(self.env_configs[direction], f"env config for {direction}")
        )
        env_cfg.env.visualize = bool(self.cfg.visualize)
        env_cfg.env.add_logger = bool(self.cfg.add_logger)
        if self.cfg.drake_scenario_path is not None:
            env_cfg.env.env_scenario_path = str(
                _existing_file(self.cfg.drake_scenario_path, "drake_scenario_path")
            )
        if self.cfg.env_n_action_steps is not None:
            env_cfg.env.n_action_steps = int(self.cfg.env_n_action_steps)
        if self.cfg.env_n_obs_steps is not None:
            env_cfg.env.n_obs_steps = int(self.cfg.env_n_obs_steps)
        if self.cfg.env_goal_threshold is not None:
            env_cfg.env.goal_threshold = float(self.cfg.env_goal_threshold)
        return env_cfg

    def _make_image_env(self, env_cfg) -> "AllegroImageWrapper":
        return AllegroImageWrapper(
            self._env.make_env(env_cfg),
            shape_meta=self.shape_meta,
            render_obs_key=self.render_obs_key,
            blender_scenario_path=self.effective_blender_scenario_path,
            blender_renderer=self.blender_renderer,
            use_blender_rgb=self.use_blender_rgb,
            render_size=int(self.cfg.render_size),
            blender_base_urls=self.blender_base_urls,
        )

    def setup_env(self):
        env_modules = _env_module_names(self.cfg.env_modules)
        self._env = _env_functions(env_modules)
        # The environment package's files are the defaults only for its own modules.
        packaged = env_modules == list(DEFAULT_ENV_MODULES)
        self.env_configs = {
            **(_packaged_env_configs() if packaged else {}),
            **_env_configs(self.cfg.env_configs),
        }
        # Without a display the environment's camera renderer aborts the process
        # instead of raising.
        if not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "The Allegro environment's cameras need an X display; run under "
                "xvfb-run (docs/ALLEGRO.md)."
            )
        self._env.register_resolvers()

        self.blender_base_urls = self.cfg.resolved_blender_base_urls()
        self.use_blender_rgb = bool(self.cfg.use_blender_rgb and self.blender_base_urls)
        self.effective_blender_scenario_path = None
        self.blender_renderer = None
        if self.use_blender_rgb:
            blender_scenario_path = self.cfg.blender_scenario_path or (
                _packaged_file(DEFAULT_BLENDER_SCENARIO_FILE) if packaged else None
            )
            self.blender_renderer = self.cfg.blender_renderer or (
                DEFAULT_BLENDER_RENDERER if packaged else None
            )
            if not (blender_scenario_path and self.blender_renderer):
                raise ValueError(
                    "Blender re-rendering needs blender_scenario_path (the Blender variant of "
                    "the environment's scenario) and blender_renderer (the environment's "
                    f"renderer of recorded plant states, as 'module:attribute'); {_SEE_DOCS}."
                )
            self.effective_blender_scenario_path = maybe_make_scaled_camera_scenario(
                base_path=_existing_file(blender_scenario_path, "blender_scenario_path"),
                target_width=int(self.cfg.render_size),
                target_height=int(self.cfg.render_size),
                enabled=bool(self.cfg.scale_blender_scenario_to_render_size),
                output_dir=self.cfg.scaled_blender_scenario_output_dir,
                scenario_label="blender",
            )

        base_cfg = self._load_env_cfg(self.cfg.direction)

        prototype_env = self._env.make_env(base_cfg)
        try:
            sample_obs_list, _ = prototype_env.reset(
                q_cameras=self._resolved_q_cameras(),
                q_initial=(
                    None
                    if self.cfg.q_initial is None
                    else np.asarray(self.cfg.q_initial, dtype=np.float64)
                ),
                q_u_goal=(
                    None
                    if self.cfg.q_u_goal is None
                    else np.asarray(self.cfg.q_u_goal, dtype=np.float64)
                ),
                seed=int(self.cfg.seed),
            )
            sample_obs = sample_obs_list[-1]
            self.camera_names = list(prototype_env.all_camera_data.keys())
            self.shape_meta = self._infer_shape_meta(
                sample_obs,
                action_space=prototype_env.action_space,
            )
            codec = prototype_env.env.codec
            self.q_a_indices = np.asarray(codec.q_a_indices, dtype=np.int64)
            self.q_u_indices = np.asarray(codec.q_u_indices, dtype=np.int64)
            self.rgb_renderer = (
                "blender"
                if self.use_blender_rgb
                else _renderer_name(prototype_env.unwrapped.scenario)
            )
            self.goal_threshold = float(prototype_env.ops.env_goal_threshold)
            action_space = prototype_env.action_space
            self.single_action_shape = tuple(action_space.shape)
            action_low = np.asarray(getattr(action_space, "low"), dtype=np.float32)
            action_high = np.asarray(getattr(action_space, "high"), dtype=np.float32)
            self.q_a_lower_limits = np.asarray(action_low[0], dtype=np.float32)
            self.q_a_upper_limits = np.asarray(action_high[0], dtype=np.float32)
        finally:
            close_fn = getattr(prototype_env, "close", None)
            if callable(close_fn):
                close_fn()

        self.render_obs_key = _canonicalize_render_obs_key(
            self.cfg.render_obs_key,
            self.camera_names,
        )
        resized_render_keys = (
            [self.render_obs_key]
            if isinstance(self.render_obs_key, str)
            else list(self.render_obs_key)
        )
        for key in resized_render_keys:
            if key not in self.shape_meta["obs"]:
                continue
            self.shape_meta["obs"][key]["shape"] = [
                int(self.cfg.render_size),
                int(self.cfg.render_size),
                3,
            ]
            self.shape_meta["obs"][key]["type"] = "rgb"
        self.image_keys = [
            key
            for key, spec in self.shape_meta["obs"].items()
            if spec.get("type") == "rgb"
        ]
        self.policy_view_keys = _camera_names_from_render_obs_key(
            self.render_obs_key,
            available_camera_names=self.camera_names,
        )
        self.env_cfg = base_cfg

        def env_fn():
            wrapped = self._make_image_env(copy.deepcopy(base_cfg))
            wrapped = gym.wrappers.PassiveEnvChecker(wrapped)
            wrapped = gym.wrappers.OrderEnforcing(wrapped)
            wrapped = gym.wrappers.TimeLimit(
                wrapped,
                max_episode_steps=int(self.cfg.max_episode_steps),
            )
            return wrapped

        num_envs = max(1, int(self.cfg.num_envs))
        self.env = gym.vector.SyncVectorEnv([env_fn for _ in range(num_envs)])
        self._num_envs = num_envs
        self._episode_envs: dict[str, AllegroImageWrapper] = {}

    def close(self) -> None:
        close_fn = getattr(getattr(self, "env", None), "close", None)
        if callable(close_fn):
            close_fn()
        for env in getattr(self, "_episode_envs", {}).values():
            env.close()

    def _policy_rgb_from_obs(self, obs: dict[str, Any]) -> np.ndarray:
        return _resolve_render_obs(
            obs,
            self.render_obs_key,
            fallback_image_keys=self.image_keys,
        )

    @staticmethod
    def _frame_width(frame: Any) -> int:
        value = np.asarray(frame)
        if value.ndim == 4 and value.shape[0] == 1:
            value = value[0]
        return int(value.shape[-2])

    def _policy_view_metadata(
        self,
        obs: dict[str, Any],
    ) -> tuple[list[str], list[int], str]:
        # Views are named by camera, like the Allegro server's control views.
        view_keys = list(self.policy_view_keys)
        if isinstance(self.render_obs_key, str):
            key = self.render_obs_key
            if key not in obs:
                raise KeyError(f"Render observation key not found: {key}")
            return view_keys, [self._frame_width(obs[key])], view_keys[0]

        render_keys = list(self.render_obs_key)
        if not render_keys:
            raise ValueError("render_obs_key list must contain at least one key")
        for key in render_keys:
            if key not in obs:
                raise KeyError(
                    f"Render observation key not found for multiview path: {key}"
                )
        view_widths = [self._frame_width(obs[key]) for key in render_keys]
        return view_keys, view_widths, "|".join(view_keys)

    @staticmethod
    def _batched_obs_value(obs: dict[str, Any], key: str) -> np.ndarray | None:
        value = obs.get(key)
        if value is None:
            return None
        value_np = np.asarray(value)
        if value_np.ndim == 1:
            value_np = value_np[None, :]
        return value_np

    def _current_q_a_from_obs(self, obs: dict[str, Any]) -> np.ndarray:
        q = self._batched_obs_value(obs, "q")
        if q is None:
            raise KeyError("Allegro observation is missing `q`.")

        q_a_indices = getattr(self, "q_a_indices", None)
        if q_a_indices is None or q.shape[-1] == len(q_a_indices):
            return np.asarray(q, dtype=np.float32)
        if q.shape[-1] <= int(np.max(q_a_indices)):
            raise ValueError(
                "Allegro observation `q` is too short to extract actuated joints: "
                f"q shape={q.shape}, q_a_indices={q_a_indices.tolist()}"
            )
        return np.asarray(q[..., q_a_indices], dtype=np.float32)

    def _clip_q_a_targets(self, q_a_targets: np.ndarray) -> np.ndarray:
        lower = getattr(self, "q_a_lower_limits", None)
        upper = getattr(self, "q_a_upper_limits", None)
        if lower is None or upper is None:
            return np.asarray(q_a_targets, dtype=np.float32)
        return np.clip(
            np.asarray(q_a_targets, dtype=np.float32),
            lower.reshape((1,) * (q_a_targets.ndim - 1) + (-1,)),
            upper.reshape((1,) * (q_a_targets.ndim - 1) + (-1,)),
        )

    @staticmethod
    def _match_q_a_batch(
        q_a_value: np.ndarray,
        *,
        batch_size: int,
        value_name: str,
    ) -> np.ndarray:
        q_a_value = np.asarray(q_a_value, dtype=np.float32)
        if q_a_value.ndim == 1:
            q_a_value = q_a_value[None, :]
        if q_a_value.ndim != 2:
            raise ValueError(
                f"Expected {value_name} with shape (B, q_a_dim), got {q_a_value.shape}"
            )
        if q_a_value.shape[0] == batch_size:
            return q_a_value
        if q_a_value.shape[0] == 1 and batch_size > 1:
            return np.repeat(q_a_value, repeats=batch_size, axis=0)
        raise ValueError(
            f"Allegro {value_name} batch does not match target batch size: "
            f"{q_a_value.shape} vs {batch_size}"
        )

    @staticmethod
    def _blend_q_a_reference(
        q_a_ref: np.ndarray,
        q_a_source: np.ndarray,
        *,
        alpha: float,
    ) -> np.ndarray:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if alpha <= 0.0:
            return np.asarray(q_a_ref, dtype=np.float32)
        if alpha >= 1.0:
            return np.asarray(q_a_source, dtype=np.float32)
        return np.asarray(
            (1.0 - alpha) * np.asarray(q_a_ref, dtype=np.float32)
            + alpha * np.asarray(q_a_source, dtype=np.float32),
            dtype=np.float32,
        )

    def _update_q_a_reference_from_observation(
        self,
        q_a_ref: np.ndarray,
        q_a_measured: np.ndarray,
        *,
        step_index: int,
    ) -> np.ndarray:
        ref_batch_size = 1 if np.asarray(q_a_ref).ndim == 1 else int(q_a_ref.shape[0])
        q_a_ref = self._match_q_a_batch(
            q_a_ref,
            batch_size=max(1, ref_batch_size),
            value_name="reference state",
        )
        update_every = max(1, int(getattr(self.cfg, "q_a_ref_update_every", 1)))
        if step_index % update_every != 0:
            return self._clip_q_a_targets(q_a_ref)
        q_a_measured = self._match_q_a_batch(
            q_a_measured,
            batch_size=q_a_ref.shape[0],
            value_name="measured joint state",
        )
        return self._clip_q_a_targets(
            self._blend_q_a_reference(
                q_a_ref,
                q_a_measured,
                alpha=float(getattr(self.cfg, "q_a_ref_obs_alpha", 1.0)),
            )
        )

    def _update_q_a_reference_from_target(
        self,
        q_a_ref: np.ndarray,
        q_a_target: np.ndarray,
    ) -> np.ndarray:
        ref_batch_size = 1 if np.asarray(q_a_ref).ndim == 1 else int(q_a_ref.shape[0])
        q_a_ref = self._match_q_a_batch(
            q_a_ref,
            batch_size=max(1, ref_batch_size),
            value_name="reference state",
        )
        q_a_target = self._match_q_a_batch(
            q_a_target,
            batch_size=q_a_ref.shape[0],
            value_name="target joint state",
        )
        return self._clip_q_a_targets(
            self._blend_q_a_reference(
                q_a_ref,
                q_a_target,
                alpha=float(getattr(self.cfg, "q_a_ref_target_alpha", 1.0)),
            )
        )

    def _policy_action_to_env_target(
        self,
        action: np.ndarray,
        *,
        q_a_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        if action.ndim != 2:
            raise ValueError(
                "Expected Allegro action with shape (B, q_a_dim), "
                f"got {action.shape}"
            )

        if self.cfg.action_mode == "absolute":
            return self._clip_q_a_targets(action)

        if q_a_ref is None:
            raise ValueError("Relative Allegro actions require an explicit q_a_ref.")
        q_a_ref = self._match_q_a_batch(
            q_a_ref,
            batch_size=action.shape[0],
            value_name="reference state",
        )

        # The policy emits joint-space deltas; the runner integrates them
        # against a held/filtered q_a_ref before sending absolute targets.
        return self._clip_q_a_targets(q_a_ref + action * float(self.cfg.action_scale))

    def _policy_state_observation(
        self,
        obs: dict[str, Any],
        *,
        step_index: int | None = 0,
    ) -> PolicyObservation:
        rgb = self._policy_rgb_from_obs(obs)
        if rgb.ndim == 3:
            rgb = rgb[None, ...]
        view_keys, view_widths, concat_rgb_key = self._policy_view_metadata(obs)
        return PolicyObservation(
            rgb=rgb,
            q_robot=self._current_q_a_from_obs(obs),
            rgb_vis=rgb.copy(),
            view_keys=view_keys,
            view_widths=view_widths,
            concat_rgb_key=concat_rgb_key,
            step_index=step_index,
            eef_pos=None,
            eef_quat=None,
            gripper_qpos=None,
            dt=self.cfg.dt,
            action_mode=self.cfg.action_mode,
        )

    @staticmethod
    def _to_uint8(frame: np.ndarray) -> np.ndarray:
        value = np.asarray(frame)
        if value.dtype == np.uint8:
            return value
        value = value.astype(np.float32)
        if value.size and float(np.max(value)) <= 1.0:
            value = value * 255.0
        return value.clip(0, 255).astype(np.uint8)

    @staticmethod
    def _policy_vis_frame(policy_vis: Any) -> np.ndarray:
        vis_frame = np.asarray(policy_vis)
        if vis_frame.ndim == 4:
            vis_frame = vis_frame[0]
        return vis_frame

    def _save_video(self, frames: list[np.ndarray], path: Path) -> None:
        if not frames:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        media.write_video(
            str(path),
            [self._to_uint8(frame) for frame in frames],
            fps=self.cfg.video_fps,
        )

    def _default_reset_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "q_cameras": self._resolved_q_cameras(),
        }
        if self.cfg.q_initial is not None:
            options["q_initial"] = np.asarray(self.cfg.q_initial, dtype=np.float64)
        if self.cfg.q_u_goal is not None:
            options["q_u_goal"] = np.asarray(self.cfg.q_u_goal, dtype=np.float64)
        return options

    def _policy_step(
        self,
        policy: BasePolicy,
        obs: dict[str, Any],
        q_a_ref: np.ndarray,
        *,
        step_index: int,
        n_envs: int,
    ) -> tuple[np.ndarray, np.ndarray, PolicyOutput, float]:
        policy_obs = self._policy_state_observation(obs, step_index=step_index)
        if self.cfg.action_mode != "absolute":
            q_a_ref = self._update_q_a_reference_from_observation(
                q_a_ref,
                self._current_q_a_from_obs(obs),
                step_index=step_index,
            )
        policy_t0 = time.perf_counter()
        policy_out: PolicyOutput = policy.predict_action(policy_obs)
        policy_inference_s = time.perf_counter() - policy_t0
        action = np.asarray(policy_out.action, dtype=np.float32)
        target_single_shape = self.single_action_shape
        if len(target_single_shape) == 2:
            chunk_len, action_dim = target_single_shape
            if action.ndim == 1:
                action = action[None, :]
            if action.ndim != 2 or action.shape[-1] != action_dim:
                raise ValueError(
                    "Policy action shape is incompatible with chunked Allegro action space: "
                    f"got {action.shape}, expected batch x {action_dim}"
                )
            if action.shape[0] != n_envs:
                if action.shape[0] == 1 and n_envs > 1:
                    action = np.repeat(action, repeats=n_envs, axis=0)
                else:
                    raise ValueError(
                        f"Expected action batch {n_envs}, got shape {action.shape}"
                    )

        else:
            target_action_ndim = len(target_single_shape)
            if action.ndim == target_action_ndim:
                action = np.expand_dims(action, axis=0)
            if action.shape[0] != n_envs:
                if action.shape[0] == 1 and n_envs > 1:
                    action = np.repeat(action, repeats=n_envs, axis=0)
                else:
                    raise ValueError(
                        f"Expected action batch {n_envs}, got shape {action.shape}"
                    )
        action = self._policy_action_to_env_target(action, q_a_ref=q_a_ref)
        if self.cfg.action_mode != "absolute":
            q_a_ref = self._update_q_a_reference_from_target(q_a_ref, action)
        if len(target_single_shape) == 2:
            # Convert the policy's delta command into one absolute joint
            # target, then repeat it across the env chunk.
            action = np.repeat(action[:, None, :], repeats=chunk_len, axis=1)
        return action, q_a_ref, policy_out, policy_inference_s

    def _episode_env(self, direction: str) -> AllegroImageWrapper:
        if direction not in self._episode_envs:
            self._episode_envs[direction] = self._make_image_env(
                self._load_env_cfg(direction)
            )
        return self._episode_envs[direction]

    def run_episode(
        self,
        policy: BasePolicy,
        seed: int,
        horizon: int,
        direction: str,
        sampler_seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one episode from the env reset seeded with `seed`.

        Returns seed, success, first_success_step, end_reason, steps, seconds,
        start, goal, goal_threshold and rgb_renderer. Success is the env's
        has_reached_goal flag when the episode first ends; end_reason is
        "goal", "out_of_bounds", "timeout" (still running after `horizon` env
        steps) or "sim_error" (the simulator failed). steps and
        first_success_step count env steps. start holds the sampled hand
        joints (q_a) and cube pose (q_u: quaternion wxyz, then xyz), goal the
        cube's goal pose. `sampler_seed` is passed to policy.reset; RemotePolicy
        sends it to the server, which seeds its sampler with it.
        """
        env = self._episode_env(direction)
        t0 = time.perf_counter()
        obs, _ = env.reset(seed=int(seed), options=self._default_reset_options())
        q = np.asarray(env.latest_raw_obs["q"], dtype=np.float64)
        start = {
            "q_a": q[self.q_a_indices].tolist(),
            "q_u": q[self.q_u_indices].tolist(),
        }
        goal = {
            "q_u": np.asarray(env.latest_raw_obs["q_u_goal"], dtype=np.float64).tolist()
        }
        if sampler_seed is None:
            policy.reset()
        else:
            policy.reset(sampler_seed=sampler_seed)
        q_a_ref = self._clip_q_a_targets(self._current_q_a_from_obs(obs).copy())

        horizon = int(horizon)
        steps = 0
        success = False
        end_reason = "timeout"
        step_index = 0
        while steps < horizon:
            action, q_a_ref, _, _ = self._policy_step(
                policy, obs, q_a_ref, step_index=step_index, n_envs=1
            )
            for _ in range(max(1, int(self.cfg.n_repeat))):
                obs, reward, terminated, truncated, info = env.step(action[0])
                steps += 1
                if terminated or truncated or steps >= horizon:
                    break
            self._step_debug_write(
                "[AllegroRunner] "
                + self._rollout_status_line(
                    step_index=step_index,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                )
            )
            policy.observe_rollout_feedback(
                self._policy_state_observation(obs, step_index=step_index + 1)
            )
            step_index += 1
            if terminated or truncated:
                success = bool(info.get("has_reached_goal", False))
                end_reason = _end_reason(
                    info, truncated=bool(truncated), horizon_reached=False
                )
                break

        return {
            "seed": int(seed),
            "success": success,
            "first_success_step": steps if success else None,
            "end_reason": end_reason,
            "steps": steps,
            "seconds": time.perf_counter() - t0,
            "start": start,
            "goal": goal,
            "goal_threshold": float(env.env.ops.env_goal_threshold),
            "rgb_renderer": self.rgb_renderer,
        }

    def run(
        self,
        policy: BasePolicy,
        options=None,
        run_tag: str | None = None,
        seeds: list[int] | None = None,
    ):
        """Roll out one episode per env, from resets seeded with `seeds`.

        `seeds` defaults to cfg.seed + env index. An env's success is its
        has_reached_goal flag when its episode first ends; the vector env
        then resets that env, and its later steps are not counted.
        """
        n_envs = int(self._num_envs)
        if seeds is None:
            seeds = [int(self.cfg.seed) + idx for idx in range(n_envs)]
        seeds = [int(seed) for seed in seeds]
        if len(seeds) != n_envs:
            raise ValueError(f"Expected {n_envs} seeds, got {len(seeds)}")
        reset_options = self._default_reset_options()
        if options:
            reset_options.update(options)

        obs, info = self.env.reset(
            seed=seeds if n_envs > 1 else seeds[0],
            options=reset_options,
        )
        del info
        policy.reset()
        q_a_ref = self._clip_q_a_targets(self._current_q_a_from_obs(obs).copy())

        max_steps = int(self.cfg.max_episode_steps)
        episode_steps = np.zeros(n_envs, dtype=np.int64)
        finished = np.zeros(n_envs, dtype=bool)
        successes = np.zeros(n_envs, dtype=bool)
        end_reasons: list[str | None] = [None] * n_envs
        first_success_steps: list[int | None] = [None] * n_envs
        last_reward: np.ndarray | None = None
        last_terminated: np.ndarray | None = None
        last_truncated: np.ndarray | None = None
        last_info: Any = None
        last_step_index: int | None = None
        timing_history: dict[str, list[float]] = {
            "policy_inference_s": [],
            "raw_env_step_s": [],
            "blender_rerender_s": [],
            "resize_s": [],
            "normalize_s": [],
            "observation_total_s": [],
            "wrapper_step_total_s": [],
        }

        videos = {
            "obs": [self._policy_rgb_from_obs(obs)],
            "policy": [],
        }
        traj = {
            "obs": [],
            "actions": [],
            "q_robot": [],
            "q_reference": [],
            "rewards": [],
            "terminated": [],
            "truncated": [],
        }

        ran = tqdm.trange(max_steps, desc="[AllegroRunner] Rollout")
        for step_index in ran:
            if np.all(finished):
                print(
                    cyan(
                        "[AllegroRunner] All envs done, stopping rollout. "
                        + self._rollout_status_line(
                            step_index=last_step_index,
                            reward=last_reward,
                            terminated=last_terminated,
                            truncated=last_truncated,
                            info=last_info,
                        )
                    )
                )
                break

            action, q_a_ref, policy_out, policy_inference_s = self._policy_step(
                policy, obs, q_a_ref, step_index=step_index, n_envs=n_envs
            )
            timing_history["policy_inference_s"].append(float(policy_inference_s))

            for _ in range(max(1, int(self.cfg.n_repeat))):
                obs, reward, terminated, truncated, info = self.env.step(action)
                terminated = np.asarray(terminated, dtype=bool)
                truncated = np.asarray(truncated, dtype=bool)
                for index in np.flatnonzero(~finished):
                    episode_steps[index] += 1
                    if not (terminated[index] or truncated[index]):
                        continue
                    # SyncVectorEnv resets a finished env in the same step and
                    # keeps the info of its last step in final_info.
                    step_info = info["final_info"][index]
                    finished[index] = True
                    successes[index] = bool(step_info.get("has_reached_goal", False))
                    end_reasons[index] = _end_reason(
                        step_info,
                        truncated=bool(truncated[index]),
                        horizon_reached=bool(episode_steps[index] >= max_steps),
                    )
                    if successes[index]:
                        first_success_steps[index] = int(episode_steps[index])
                obs = _with_final_observations(obs, info)
            env_timing_summary = self._latest_env_timing_summary()
            for key in timing_history:
                if key == "policy_inference_s":
                    continue
                timing_history[key].append(float(env_timing_summary.get(key, np.nan)))

            reward = np.asarray(reward, dtype=np.float32)
            last_reward = reward.copy()
            last_terminated = terminated.copy()
            last_truncated = truncated.copy()
            last_info = info
            last_step_index = step_index

            videos["obs"].append(self._policy_rgb_from_obs(obs))
            if policy_out.info is not None and "policy_vis" in policy_out.info:
                videos["policy"].append(
                    self._policy_vis_frame(policy_out.info["policy_vis"])
                )

            traj["obs"].append({k: np.asarray(v) for k, v in obs.items()})
            traj["actions"].append(action.copy())
            traj["q_robot"].append(self._current_q_a_from_obs(obs).copy())
            traj["q_reference"].append(q_a_ref.copy())
            traj["rewards"].append(reward.copy())
            traj["terminated"].append(terminated.copy())
            traj["truncated"].append(truncated.copy())
            # Per-step raw artifacts when MotionPolicyCfg.save_artifacts is on.
            _raw = (policy_out.info or {}).get("raw_artifacts") if policy_out.info else None
            if _raw is not None:
                for _k, _v in _raw.items():
                    traj.setdefault(f"raw__{_k}", []).append(np.asarray(_v))
                    traj.setdefault(f"raw__{_k}__step", []).append(np.int32(step_index))

            feedback = policy.observe_rollout_feedback(
                self._policy_state_observation(obs, step_index=step_index + 1)
            )
            del feedback

            if rr is not None and self.server_uri is not None:
                rr.set_time("frame_index", timestamp=step_index)
                rgb = self._policy_rgb_from_obs(obs)
                rr.log(
                    "vis/obs",
                    rr.Image(self._to_uint8(rgb[0] if rgb.ndim == 4 else rgb)),
                )
                if policy_out.info is not None and "policy_vis" in policy_out.info:
                    rr.log(
                        "vis/policy",
                        rr.Image(
                            self._to_uint8(
                                self._policy_vis_frame(policy_out.info["policy_vis"])
                            )
                        ),
                    )

            if isinstance(info, dict):
                self._step_debug_write(
                    "[AllegroRunner] "
                    + self._rollout_status_line(
                        step_index=step_index,
                        reward=reward,
                        terminated=terminated,
                        truncated=truncated,
                        info=info,
                    )
                )

        run_key = (
            self._sanitize_run_tag(run_tag)
            if run_tag is not None
            else time.strftime("run_%Y%m%d_%H%M%S")
        )
        save_dir = Path(self.cfg.output_dir).expanduser() / run_key
        if self.cfg.save_videos:
            for key, frames in videos.items():
                if not frames:
                    continue
                self._save_video(
                    frames,
                    save_dir / "videos" / f"{key}.mp4",
                )

        if self.cfg.save_trajectory:
            save_dir.mkdir(parents=True, exist_ok=True)
            def _stack_or_object(values):
                if not values:
                    return np.array([], dtype=object)
                try:
                    return np.stack(values, axis=0)
                except (ValueError, TypeError):
                    out = np.empty(len(values), dtype=object)
                    for i, v in enumerate(values):
                        out[i] = v
                    return out

            extra_raw = {k: _stack_or_object(v) for k, v in traj.items() if k.startswith("raw__")}
            np.savez_compressed(
                save_dir / "trajectory.npz",
                actions=np.asarray(traj["actions"], dtype=np.float32),
                q_robot=np.asarray(traj["q_robot"], dtype=np.float32),
                q_reference=np.asarray(traj["q_reference"], dtype=np.float32),
                rewards=np.asarray(traj["rewards"], dtype=np.float32),
                terminated=np.asarray(traj["terminated"], dtype=bool),
                truncated=np.asarray(traj["truncated"], dtype=bool),
                **extra_raw,
            )
            with open(save_dir / "trajectory_meta.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "render_obs_key": self.render_obs_key,
                        "view_metadata": self._policy_view_metadata(obs),
                        "num_envs": n_envs,
                        "seeds": seeds,
                        "env_successes": successes.tolist(),
                        "end_reasons": end_reasons,
                        "episode_steps": episode_steps.tolist(),
                        "goal_threshold": self.goal_threshold,
                        "rgb_renderer": self.rgb_renderer,
                    },
                    f,
                    indent=2,
                    default=str,
                )

        if self.cfg.save_rrd and rr is not None and self.server_uri is not None:
            if hasattr(rr, "save"):
                rr.save(str(save_dir / "recording.rrd"))

        all_videos = [videos]
        timing_summary = {
            key: float(np.nanmean(values))
            for key, values in timing_history.items()
            if not np.all(np.isnan(values))
        }
        return {
            "seeds": seeds,
            "env_successes": successes.copy(),
            "end_reasons": end_reasons,
            "first_success_steps": first_success_steps,
            "episode_steps": episode_steps.copy(),
            "goal_threshold": self.goal_threshold,
            "videos": videos,
            "all_videos": all_videos,
            "last_step_index": last_step_index,
            "last_terminated": last_terminated,
            "last_truncated": last_truncated,
            "last_info": last_info,
            "timing_history": timing_history,
            "timing_summary": timing_summary,
            "rgb_renderer": self.rgb_renderer,
            "save_dir": str(save_dir),
            "demo_keys": [run_key],
        }

