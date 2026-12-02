"""Tests of the Allegro evaluation setup: configs, seeded resets and success.

The env tests build without cameras. The rendering test needs an X display
(run under xvfb-run).
"""

import os
import unittest

import numpy as np
from pydrake.all import AngleAxis, Quaternion, RollPitchYaw, RotationMatrix

from crm.hardware_station.station import load_scenario
from neural_jacobian_release.allegro.env import get_default_q_cameras, make_env
from neural_jacobian_release.common.config import (
    load_hydra_cfg,
    register_resolvers,
)
from neural_jacobian_release.common.paths import (
    NEURAL_JACOBIAN_DIR,
    SCENARIOS_DIR,
)
from neural_jacobian_release.common.scenario_renderer import ScenarioRenderer

CONFIGS = {
    "clockwise": "eval_clockwise",
    "counterclockwise": "eval_counterclockwise",
}
SEEDS = range(8)


def _load_cfg(direction: str):
    register_resolvers()
    cfg = load_hydra_cfg(
        path=NEURAL_JACOBIAN_DIR
        / "allegro"
        / "config"
        / f"{CONFIGS[direction]}.yaml"
    )
    cfg.env.visualize = False
    return cfg


def _rotation(q_u: np.ndarray) -> RotationMatrix:
    return RotationMatrix(Quaternion(q_u[:4] / np.linalg.norm(q_u[:4])))


class EvalConfigTest(unittest.TestCase):
    def test_configs(self) -> None:
        modes = {
            "clockwise": "relative_minus_ninety_yaw_from_start",
            "counterclockwise": "relative_plus_ninety_yaw_from_start",
        }
        for direction, mode in modes.items():
            cfg = _load_cfg(direction)
            self.assertEqual(list(cfg.keys()), ["env"])
            self.assertEqual(cfg.env.q_u_goal_discrete_state_mode, mode)
            self.assertEqual(cfg.env.goal_threshold, 0.06)
            self.assertEqual(
                cfg.env.env_scenario_path,
                str(SCENARIOS_DIR / "allegro_hand_and_box_3cam.scenario.yaml"),
            )

    def test_blender_scenario_matches_the_env_scenario(self) -> None:
        # Same models, plant and drivers; the cameras differ only in renderer.
        def scene(path):
            text = path.read_text()
            return (
                text[text.index("directives:") : text.index("cameras:")],
                text[text.index("plant_config:") :],
            )

        gl_path = SCENARIOS_DIR / "allegro_hand_and_box_3cam.scenario.yaml"
        blender_path = (
            SCENARIOS_DIR / "allegro_hand_and_box_3cam_blender.scenario.yaml"
        )
        self.assertEqual(scene(gl_path), scene(blender_path))
        gl = load_scenario(filename=gl_path)
        blender = load_scenario(filename=blender_path)
        self.assertEqual(
            [camera.name for camera in gl.cameras.values()],
            ["camera_0", "camera_1", "camera_2"],
        )
        for gl_camera, blender_camera in zip(
            gl.cameras.values(), blender.cameras.values(), strict=True
        ):
            self.assertEqual(gl_camera.name, blender_camera.name)
            self.assertEqual((gl_camera.width, gl_camera.height), (480, 480))
            for field in ("width", "height", "center_x", "center_y", "X_PB", "X_BD"):
                self.assertEqual(
                    repr(getattr(gl_camera, field)),
                    repr(getattr(blender_camera, field)),
                )
            self.assertEqual(gl_camera.focal_x(), blender_camera.focal_x())
            self.assertEqual(gl_camera.focal_y(), blender_camera.focal_y())
            self.assertEqual(blender_camera.renderer_name, "blender")

    def test_default_camera_poses(self) -> None:
        q_cameras = get_default_q_cameras()
        self.assertEqual(sorted(q_cameras), ["camera_0", "camera_1", "camera_2"])
        np.testing.assert_allclose(q_cameras["camera_0"][4:], [0.065, 0.0, 0.35])
        np.testing.assert_allclose(
            q_cameras["camera_0"][:4],
            RollPitchYaw(np.pi, 0.0, 0.0).ToQuaternion().wxyz(),
        )


class SeededResetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.envs = {
            direction: make_env(_load_cfg(direction), use_cameras=False)
            for direction in CONFIGS
        }

    def _start_and_goal(self, direction: str, seed: int):
        env = self.envs[direction]
        obs, _ = env.reset(seed=seed)
        return np.array(obs[-1]["q"]), np.array(obs[-1]["q_u_goal"])

    def test_same_seed_same_start_and_goal(self) -> None:
        for direction in CONFIGS:
            q_a, goal_a = self._start_and_goal(direction, 3)
            self._start_and_goal(direction, 4)
            q_b, goal_b = self._start_and_goal(direction, 3)
            np.testing.assert_array_equal(q_a, q_b)
            np.testing.assert_array_equal(goal_a, goal_b)

    def test_different_seeds_different_starts(self) -> None:
        starts = [self._start_and_goal("clockwise", seed)[0] for seed in SEEDS]
        self.assertEqual(len({start.tobytes() for start in starts}), len(SEEDS))

    def test_start_distribution(self) -> None:
        codec = self.envs["clockwise"].env.codec
        for seed in SEEDS:
            q, goal = self._start_and_goal("clockwise", seed)
            q_u = q[codec.q_u_indices]
            self.assertTrue(0.055 <= q_u[4] <= 0.075)
            self.assertTrue(-0.01 <= q_u[5] <= 0.01)
            self.assertTrue(np.all((0.0 <= q[codec.q_a_indices]) & (q[codec.q_a_indices] <= 0.1)))
            np.testing.assert_allclose(goal[4:6], [0.065, 0.0])

    def test_goal_turn_sign(self) -> None:
        # The goal is the start turned about world z by -90 (clockwise) or
        # +90 (counterclockwise) degrees, give or take the two extra yaws of
        # at most 0.1 rad each.
        signs = {"clockwise": -1.0, "counterclockwise": 1.0}
        codec = self.envs["clockwise"].env.codec
        for direction, sign in signs.items():
            for seed in SEEDS:
                q, goal = self._start_and_goal(direction, seed)
                turn = AngleAxis(
                    _rotation(goal)
                    .multiply(_rotation(q[codec.q_u_indices]).inverse())
                    .ToQuaternion()
                )
                axis = np.asarray(turn.axis())
                self.assertGreater(abs(axis[2]), 0.999, (direction, seed))
                z_degrees = np.degrees(turn.angle()) * np.sign(axis[2])
                self.assertLess(abs(z_degrees - sign * 90.0), 11.5, (direction, seed))


class SuccessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = _load_cfg("clockwise")
        cls.env = make_env(cls.cfg, use_cameras=False)
        cls.codec = cls.env.env.codec
        cls.ops = cls.env.ops

    def _hold(self, q: np.ndarray) -> np.ndarray:
        return np.tile(q[self.codec.q_a_indices], (int(self.cfg.env.n_action_steps), 1))

    def test_far_from_goal_is_not_success(self) -> None:
        obs, _ = self.env.reset(seed=0)
        _, reward, terminated, _, info = self.env.step(self._hold(obs[-1]["q"]))
        self.assertFalse(info["has_reached_goal"])
        self.assertFalse(terminated)
        self.assertEqual(reward, 0.0)

    def test_cube_at_goal_ends_the_episode_as_success(self) -> None:
        obs, _ = self.env.reset(seed=0)
        goal = np.array(obs[-1]["q_u_goal"])
        q = np.array(obs[-1]["q"])
        q[self.codec.q_u_indices] = goal
        obs, _ = self.env.reset(seed=0, q_initial=q, q_u_goal=goal)
        _, _, terminated, truncated, info = self.env.step(self._hold(q))
        self.assertTrue(info["has_reached_goal"])
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_threshold(self) -> None:
        # 0.5 x angle (rad) + 0.5 x distance (m) < 0.06: 6.875 degrees of
        # pure rotation or 0.12 m of pure translation.
        start = np.array([1.0, 0.0, 0.0, 0.0, 0.065, 0.0, 0.041])
        for degrees, success in ((6.8, True), (7.0, False)):
            turned = start.copy()
            turned[:4] = RollPitchYaw(0, 0, np.radians(degrees)).ToQuaternion().wxyz()
            self.assertEqual(self.ops.q_u_close_to_goal(turned, start), success)
        for meters, success in ((0.11, True), (0.13, False)):
            moved = start.copy()
            moved[4] += meters
            self.assertEqual(self.ops.q_u_close_to_goal(moved, start), success)


@unittest.skipUnless(os.environ.get("DISPLAY"), "RenderEngineGl needs an X display")
class ScenarioRendererTest(unittest.TestCase):
    def test_rerender_with_the_env_scenario_reproduces_the_env_images(self) -> None:
        cfg = _load_cfg("clockwise")
        env = make_env(cfg)
        obs, _ = env.reset(seed=1, q_cameras=get_default_q_cameras())
        q = obs[-1]["q"]
        obs, *_ = env.step(
            np.tile(q[env.env.codec.q_a_indices], (int(cfg.env.n_action_steps), 1))
        )
        renderer = ScenarioRenderer(cfg.env.env_scenario_path)
        images = renderer.render(obs[-1]["qv"], time=obs[-1]["time"])
        self.assertEqual(sorted(images), ["camera_0", "camera_1", "camera_2"])
        for camera_name, image in images.items():
            np.testing.assert_array_equal(
                image, obs[-1][f"color_image_{camera_name}"]
            )


if __name__ == "__main__":
    unittest.main()
