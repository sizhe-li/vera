from __future__ import annotations

from typing import Any

import gymnasium
from omegaconf import DictConfig
from pydrake.all import RigidTransform

from neural_jacobian_release.allegro.env.converter import (
    get_default_q_cameras,
    make_env as make_common_env,
    make_env_and_ops,
    make_ops as make_ops_from_cfg,
)
from neural_jacobian_release.allegro.env.ops import AllegroEnvOps
from neural_jacobian_release.common.common_env import CommonEnv


class AllegroEnvWrapper(gymnasium.Wrapper):
    """Thin public wrapper that mirrors the iiwa-style env entrypoint."""

    def __init__(self, env: CommonEnv, cfg: DictConfig) -> None:
        super().__init__(env)
        self.cfg = cfg
        self.ops = env.ops
        self.all_camera_data = self.env.unwrapped.all_camera_data
        self.observation_update_period = (
            self.env.unwrapped.observation_update_period
        )
        self.n_action_steps = self.env.unwrapped.n_action_steps
        self.n_obs_steps = self.env.unwrapped.n_obs_steps
        self.time_step_per_action = self.env.unwrapped.time_step_per_action
        self.meshcat = self.env.unwrapped.meshcat

    def reset(
        self,
        *,
        q_initial: Any | None = None,
        q_u_goal: Any | None = None,
        q_cameras: dict[str, Any] | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> tuple[Any, dict[str, Any]]:
        return self.env.reset(
            q_initial=q_initial,
            q_u_goal=q_u_goal,
            q_cameras=q_cameras,
            seed=seed,
            **kwargs,
        )

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return self.env.step(action)

    def get_state(self) -> Any:
        return self.env.get_state()

    def get_full_state(self) -> Any:
        return self.env.get_full_state()

    def set_full_state(self, full_state: Any) -> None:
        self.env.set_full_state(full_state)

    def set_gravity(self, gravity_vector: Any) -> None:
        self.env.set_gravity(gravity_vector)

    def get_camera_intrinsics(self, camera_name: str) -> Any:
        return self.env.get_camera_intrinsics(camera_name)

    def get_camera_images(self, camera_name: str) -> dict[str, Any]:
        return self.env.unwrapped.get_camera_images(camera_name)

    def render_from_camera(self, camera_name: str) -> dict[str, Any]:
        return self.env.render_from_camera(camera_name)

    def set_camera_pose(self, camera_name: str, pose: RigidTransform) -> None:
        self.env.unwrapped.set_camera_pose(camera_name, pose)

    def get_camera_pose(self, camera_name: str) -> RigidTransform:
        return self.env.unwrapped.get_camera_pose(camera_name)


def make_env(
    cfg: DictConfig,
    *,
    use_cameras: bool = True,
    visualize: bool | None = None,
    add_logger: bool | None = None,
) -> AllegroEnvWrapper:
    """Construct the default interactive Allegro env wrapper."""
    env, _ = make_env_and_ops(
        cfg,
        visualize=visualize,
        add_logger=add_logger,
        use_cameras=use_cameras,
    )
    return AllegroEnvWrapper(env, cfg)


def make_image_env(
    cfg: DictConfig,
    *,
    use_cameras: bool = True,
    visualize: bool | None = None,
    add_logger: bool | None = None,
    gym_sync: bool = True,
) -> gymnasium.Env:
    """Construct an Allegro env with stacked observations."""
    from neural_jacobian_release.allegro.env.image_converter import (
        GymSyncComplianceWrapper,
        ImageEnvWrapper,
    )

    env: gymnasium.Env = make_env(
        cfg,
        use_cameras=use_cameras,
        visualize=visualize,
        add_logger=add_logger,
    )
    env = ImageEnvWrapper(env)
    if gym_sync:
        env = GymSyncComplianceWrapper(env)
    return env


__all__ = [
    "AllegroEnvWrapper",
    "make_common_env",
    "make_env_and_ops",
    "make_env",
    "make_image_env",
    "get_default_q_cameras",
    "make_ops_from_cfg",
]
