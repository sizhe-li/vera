from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium.spaces import Box, Dict, Tuple

from neural_jacobian_release.common.common_env import (
    get_color_image_port_name_from_camera_name,
)


def stack_obs_list(
    obs_list: list[dict[str, Any]], keys: list[str]
) -> dict[str, np.ndarray]:
    """Stack a history of dict observations into dict-of-arrays."""
    out: dict[str, np.ndarray] = {}
    for key in keys:
        values = [obs[key] for obs in obs_list]
        if np.isscalar(values[0]):
            out[key] = np.asarray(values, dtype=np.float32).reshape(len(values), 1)
        else:
            out[key] = np.stack(values, axis=0)
    return out


class GymSyncComplianceWrapper(gymnasium.Wrapper):
    """
    Make the wrapped env compatible with GymSync-style reset options.

    GymSync passes reset kwargs inside `options`, while plain Gymnasium users
    often pass them directly.
    """

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Any, dict[str, Any]]:
        reset_kwargs: dict[str, Any] = {}
        if options is not None:
            reset_kwargs.update(options)
        reset_kwargs.update(kwargs)
        if seed is not None:
            reset_kwargs["seed"] = seed

        obs, info = self.env.reset(**reset_kwargs)
        return obs, {} if info is None else info


class ImageEnvWrapper(gymnasium.Wrapper):
    """
    Convert `list[dict]` observations into stacked `dict[str, np.ndarray]`.

    This wrapper is safe for vectorized env creation because it does not call
    `reset()` during initialization.
    """

    _FLOAT32_KEYS = {"q", "q_u_goal", "qv", "time"}

    def __init__(self, env: gymnasium.Env) -> None:
        super().__init__(env)

        base_space = self.env.observation_space
        assert isinstance(base_space, Tuple)
        assert len(base_space.spaces) > 0

        step_space = base_space.spaces[0]
        assert isinstance(step_space, Dict)

        self._obs_keys = list(step_space.spaces.keys())
        self._camera_names = list(getattr(self.env, "all_camera_data", {}).keys())
        self._color_keys = {
            get_color_image_port_name_from_camera_name(camera_name)
            for camera_name in self._camera_names
        }
        self.n_obs_steps = len(base_space.spaces)

        stacked_spaces: dict[str, Box] = {}
        for key, space in step_space.spaces.items():
            assert isinstance(space, Box)
            key_shape = (1,) if key == "time" else space.shape
            low = 0.0 if key == "time" else -np.inf
            stacked_spaces[key] = Box(
                low=low,
                high=np.inf,
                shape=(self.n_obs_steps, *key_shape),
                dtype=np.float32,
            )

        self.observation_space = Dict(stacked_spaces)

    def _normalize_single_obs(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        normalized: dict[str, np.ndarray] = {}
        for key, value in obs.items():
            if key == "time" and np.isscalar(value):
                normalized[key] = np.array([value], dtype=np.float32)
                continue

            array = np.asarray(value)
            if key in self._color_keys:
                normalized[key] = array.astype(np.float32) / 255.0
            elif key in self._FLOAT32_KEYS or array.dtype.kind in {"f", "i", "u"}:
                normalized[key] = array.astype(np.float32)
            else:
                normalized[key] = array

        return normalized

    def reset(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs_list, info = self.env.reset(**kwargs)
        normalized_obs = [self._normalize_single_obs(obs) for obs in obs_list]
        return stack_obs_list(normalized_obs, self._obs_keys), info

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs_list, reward, terminated, truncated, info = self.env.step(action)
        normalized_obs = [self._normalize_single_obs(obs) for obs in obs_list]
        return (
            stack_obs_list(normalized_obs, self._obs_keys),
            reward,
            terminated,
            truncated,
            info,
        )


__all__ = [
    "GymSyncComplianceWrapper",
    "ImageEnvWrapper",
    "stack_obs_list",
]
