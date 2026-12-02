"""End-to-end integration smoke test for the Allegro env.

The env builds from the clockwise evaluation config, resets (exercising the
Drake collision checker, q codec, and the cube reset sampling), and steps. Its
cameras render with RenderEngineGl, which needs an X display (xvfb-run).
"""

import os
import unittest

import numpy as np

from neural_jacobian_release.allegro.env.converter import (
    make_env_and_ops as make_allegro_env_and_ops,
)
from neural_jacobian_release.common.config import (
    load_hydra_cfg,
    register_resolvers,
)
from neural_jacobian_release.common.paths import NEURAL_JACOBIAN_DIR


def _load_cfg(config_name: str):
    register_resolvers()
    cfg = load_hydra_cfg(
        path=NEURAL_JACOBIAN_DIR / "allegro" / "config" / f"{config_name}.yaml"
    )
    cfg.env.visualize = False
    return cfg


@unittest.skipUnless(os.environ.get("DISPLAY"), "RenderEngineGl needs an X display")
class AllegroEnvIntegrationTest(unittest.TestCase):
    # 16-DOF Allegro hand (q_a) + 7-DOF floating box (q_u).
    EXPECTED_Q_DIM = 23
    EXPECTED_Q_A_DIM = 16
    EXPECTED_Q_U_DIM = 7

    @classmethod
    def setUpClass(cls) -> None:
        cls.env, cls.ops = make_allegro_env_and_ops(_load_cfg("eval_clockwise"))
        cls.codec = cls.env.codec

    def test_dims(self) -> None:
        self.assertEqual(self.env.q_dim, self.EXPECTED_Q_DIM)
        self.assertEqual(self.env.q_a_dim, self.EXPECTED_Q_A_DIM)
        self.assertEqual(self.env.q_u_dim, self.EXPECTED_Q_U_DIM)
        self.assertEqual(self.env.action_space.shape[1], self.EXPECTED_Q_A_DIM)

    def test_ops_collision_checker_injected(self) -> None:
        self.assertIs(self.ops.collision_checker, self.env.collision_checker)
        self.assertIsNotNone(self.env.collision_checker)

    def test_reset_and_step(self) -> None:
        # reset exercises collision-free sampling + cube discrete-state goals.
        obs, _info = self.env.reset(seed=0)
        self.assertEqual(len(obs), self.env.n_obs_steps)
        self.assertEqual(
            np.asarray(obs[-1]["q"]).shape, (self.EXPECTED_Q_DIM,)
        )
        self.assertEqual(
            np.asarray(obs[-1]["q_u_goal"]).shape, (self.EXPECTED_Q_U_DIM,)
        )
        action = np.zeros(self.env.action_space.shape)
        obs, _reward, terminated, truncated, _info = self.env.step(action)
        self.assertEqual(
            np.asarray(obs[-1]["q"]).shape, (self.EXPECTED_Q_DIM,)
        )

    def test_codec_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        q = rng.standard_normal(self.codec.q_dim)
        np.testing.assert_allclose(
            self.codec.q_vec_from_dict(self.codec.q_dict_from_vec(q)), q
        )


if __name__ == "__main__":
    unittest.main()
