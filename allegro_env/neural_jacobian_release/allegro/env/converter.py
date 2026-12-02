"""Allegro-specific helpers for constructing `CommonEnv` and presets."""

from __future__ import annotations

import numpy as np
from omegaconf import DictConfig
from pydrake.all import RollPitchYaw

from neural_jacobian_release.allegro.env.ops import (
    AllegroEnvOps,
)
from neural_jacobian_release.common.common_env import CommonEnv


def make_ops(cfg: DictConfig) -> AllegroEnvOps:
    """Construct `AllegroEnvOps` from Allegro config."""
    return AllegroEnvOps(
        q_u_init_xy_lb=cfg.env.q_u_init_xy_lb,
        q_u_init_xy_ub=cfg.env.q_u_init_xy_ub,
        q_u_init_discrete_state_lb=cfg.env.q_u_init_discrete_state_lb,
        q_u_init_discrete_state_ub=cfg.env.q_u_init_discrete_state_ub,
        q_u_init_additional_yaw_lb=cfg.env.q_u_init_additional_yaw_lb,
        q_u_init_additional_yaw_ub=cfg.env.q_u_init_additional_yaw_ub,
        q_u_goal_xy_lb=cfg.env.q_u_goal_xy_lb,
        q_u_goal_xy_ub=cfg.env.q_u_goal_xy_ub,
        q_u_goal_discrete_state_lb=cfg.env.q_u_goal_discrete_state_lb,
        q_u_goal_discrete_state_ub=cfg.env.q_u_goal_discrete_state_ub,
        q_u_goal_additional_yaw_lb=cfg.env.q_u_goal_additional_yaw_lb,
        q_u_goal_additional_yaw_ub=cfg.env.q_u_goal_additional_yaw_ub,
        q_u_goal_additional_angle_lb=cfg.env.q_u_goal_additional_angle_lb,
        q_u_goal_additional_angle_ub=cfg.env.q_u_goal_additional_angle_ub,
        q_u_goal_discrete_state_mode=cfg.env.get(
            "q_u_goal_discrete_state_mode", "absolute"
        ),
        q_a_init_lb=cfg.env.q_a_init_lb,
        q_a_init_ub=cfg.env.q_a_init_ub,
        q_a_lb=cfg.env.q_a_lb,
        q_a_ub=cfg.env.q_a_ub,
        q_u_xyz_lb=cfg.env.q_u_xyz_lb,
        q_u_xyz_ub=cfg.env.q_u_xyz_ub,
        env_goal_threshold=cfg.env.goal_threshold,
    )


def make_env(
    cfg: DictConfig,
    *,
    ops: AllegroEnvOps | None = None,
    visualize: bool | None = None,
    add_logger: bool | None = None,
    use_cameras: bool = True,
) -> CommonEnv:
    """
    Construct Allegro `CommonEnv` from config.

    Args:
    ----
        cfg: Allegro config.
        ops: Optional pre-built Allegro env ops.
        visualize: Optional Meshcat override.
        add_logger: Optional logger override.
        use_cameras: Whether camera observations are enabled.
    """
    if ops is None:
        ops = make_ops(cfg)

    if visualize is None:
        visualize = bool(cfg.env.visualize)

    if add_logger is None:
        add_logger = bool(cfg.env.add_logger)

    return CommonEnv(
        ops=ops,
        v_limit=cfg.env.v_limit,
        resample_action=cfg.env.resample_action,
        time_limit=cfg.env.time_limit,
        n_action_steps=cfg.env.n_action_steps,
        n_obs_steps=cfg.env.n_obs_steps,
        time_step_per_action=cfg.env.time_step_per_action,
        observation_update_period=cfg.env.observation_update_period,
        scenario_path=cfg.env.env_scenario_path,
        visualize=visualize,
        add_logger=add_logger,
        pad_action_with_curr_u=cfg.env.pad_action_with_curr_u,
        pad_action_v_limit=cfg.env.v_limit,
        use_cameras=use_cameras,
    )


def make_env_and_ops(
    cfg: DictConfig,
    *,
    visualize: bool | None = None,
    add_logger: bool | None = None,
    use_cameras: bool = True,
) -> tuple[CommonEnv, AllegroEnvOps]:
    """Construct both env ops and env in one call."""
    ops = make_ops(cfg)
    env = make_env(
        cfg=cfg,
        ops=ops,
        visualize=visualize,
        add_logger=add_logger,
        use_cameras=use_cameras,
    )
    return env, ops


def get_default_q_cameras() -> dict[str, np.ndarray]:
    """
    Return default camera poses for the Allegro camera scenario.

    The keys match the camera names used in
    `allegro_hand_and_box_3cam.scenario.yaml`. The poses are those the
    Allegro-Sim data was generated and rendered with.
    """
    camera_translation_top_down = np.array([0.065, 0.0, 0.35])
    camera_rotation_top_down = RollPitchYaw(np.pi, 0.0, 0.0)
    q_camera_top_down = np.concatenate(
        [
            camera_rotation_top_down.ToQuaternion().wxyz(),
            camera_translation_top_down,
        ]
    )

    camera_translation_plus_x_minus_y = np.array([0.265, -0.2, 0.3])
    camera_rotation_plus_x_minus_y = RollPitchYaw(-2.35, 0.0, 0.792)
    q_camera_plus_x_minus_y = np.concatenate(
        [
            camera_rotation_plus_x_minus_y.ToQuaternion().wxyz(),
            camera_translation_plus_x_minus_y,
        ]
    )

    camera_translation_minus_x_plus_y = np.array([-0.177, 0.16, 0.3])
    camera_rotation_minus_x_plus_y = RollPitchYaw(
        -2.3864969483899725,
        0.0,
        -2.1156602422464403,
    )
    q_camera_minus_x_plus_y = np.concatenate(
        [
            camera_rotation_minus_x_plus_y.ToQuaternion().wxyz(),
            camera_translation_minus_x_plus_y,
        ]
    )

    return {
        "camera_0": q_camera_top_down,
        "camera_1": q_camera_plus_x_minus_y,
        "camera_2": q_camera_minus_x_plus_y,
    }
