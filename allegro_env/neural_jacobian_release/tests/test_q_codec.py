"""Golden tests for the Drake-native q codec (``QCodec``).

Run with:

    python -m pytest --pyargs neural_jacobian_release.tests.test_q_codec
"""

import unittest

import numpy as np

from neural_jacobian_release.common.q_codec import QCodec
from neural_jacobian_release.tests.allegro_station import (
    CAMERA_BODY_NAMES,
    MODEL_NAMES,
    make_allegro_station,
)


class QCodecGoldenTest(unittest.TestCase):
    """
    Golden test against a known scenario.

    `allegro_hand_and_box_3cam` adds the cube `box` (model instance 2), then
    the 16-joint hand `allegro_hand_right` (3), so the codec orders the models
    as [box, allegro_hand_right]. q follows the plant's position order: the
    hand joints joint_0..joint_15 come first and the cube's floating joint
    (quaternion wxyz, then xyz) after them, the same [hand 16, cube 7] layout
    as the qpos recorded in the Allegro-Sim data.
    """

    # --- golden expectations ---
    EXPECTED_MODEL_ORDER = ["box", "allegro_hand_right"]
    EXPECTED_ROBOTS = ["allegro_hand_right"]
    EXPECTED_OBJECTS = ["box"]
    EXPECTED_Q_DIM = 23
    EXPECTED_Q_A_DIM = 16
    EXPECTED_Q_U_DIM = 7
    EXPECTED_Q_A_INDICES = list(range(16))
    EXPECTED_Q_U_INDICES = list(range(16, 23))
    EXPECTED_SLICES = {
        "allegro_hand_right": list(range(16)),
        "box": list(range(16, 23)),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.station, cls.plant, cls.scene_graph = make_allegro_station()
        cls.codec = QCodec(cls.plant, MODEL_NAMES)

    def test_model_order_follows_plant(self) -> None:
        self.assertEqual(self.codec.model_names, self.EXPECTED_MODEL_ORDER)

    def test_robot_object_split(self) -> None:
        self.assertEqual(self.codec.robot_names, self.EXPECTED_ROBOTS)
        self.assertEqual(self.codec.object_names, self.EXPECTED_OBJECTS)

    def test_dims(self) -> None:
        self.assertEqual(self.codec.q_dim, self.EXPECTED_Q_DIM)
        self.assertEqual(self.codec.q_a_dim, self.EXPECTED_Q_A_DIM)
        self.assertEqual(self.codec.q_u_dim, self.EXPECTED_Q_U_DIM)
        # The floating camera bodies are in the plant but not in q.
        self.assertEqual(
            self.plant.num_positions(),
            self.codec.q_dim + 7 * len(CAMERA_BODY_NAMES),
        )

    def test_exact_indices(self) -> None:
        self.assertEqual(
            list(self.codec.q_a_indices), self.EXPECTED_Q_A_INDICES
        )
        self.assertEqual(
            list(self.codec.q_u_indices), self.EXPECTED_Q_U_INDICES
        )

    def test_indices_partition(self) -> None:
        a = list(self.codec.q_a_indices)
        u = list(self.codec.q_u_indices)
        # Disjoint and covering range(q_dim).
        self.assertEqual(set(a) & set(u), set())
        self.assertEqual(sorted(a + u), list(range(self.codec.q_dim)))

    def test_per_model_split(self) -> None:
        # q = [0, 1, ..., 22] must split into the known per-model blocks.
        q = np.arange(self.codec.q_dim, dtype=float)
        q_dict = self.codec.q_dict_from_vec(q)
        self.assertEqual(set(q_dict), set(self.EXPECTED_SLICES))
        for name, expected in self.EXPECTED_SLICES.items():
            np.testing.assert_array_equal(q_dict[name], expected)

    def test_vec_dict_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        q = rng.standard_normal(self.codec.q_dim)
        q_round = self.codec.q_vec_from_dict(self.codec.q_dict_from_vec(q))
        np.testing.assert_allclose(q_round, q)

    def test_q_a_q_u_gather_matches_split(self) -> None:
        # Gathering q_a/q_u indices must equal concatenating the robot/object
        # per-model blocks, in model order.
        q = np.arange(self.codec.q_dim, dtype=float)
        q_dict = self.codec.q_dict_from_vec(q)
        expected_q_a = np.concatenate(
            [q_dict[n] for n in self.codec.model_names if n in self.codec.robot_names]
        )
        expected_q_u = np.concatenate(
            [q_dict[n] for n in self.codec.model_names if n in self.codec.object_names]
        )
        np.testing.assert_array_equal(q[self.codec.q_a_indices], expected_q_a)
        np.testing.assert_array_equal(q[self.codec.q_u_indices], expected_q_u)

    def test_hand_joint_order(self) -> None:
        # q_a is joint_0, ..., joint_15 in that order.
        hand = self.plant.GetModelInstanceByName("allegro_hand_right")
        for i, q_index in enumerate(self.EXPECTED_Q_A_INDICES):
            joint = self.plant.GetJointByName(f"joint_{i}", hand)
            self.assertEqual(joint.position_start(), q_index)

    def test_ordering_is_input_order_independent(self) -> None:
        # The codec sorts by model-instance index, so any input order yields
        # the same canonical layout.
        shuffled = QCodec(self.plant, ["box", "allegro_hand_right"])
        self.assertEqual(shuffled.model_names, self.EXPECTED_MODEL_ORDER)
        np.testing.assert_array_equal(
            shuffled.q_a_indices, self.codec.q_a_indices
        )
        np.testing.assert_array_equal(
            shuffled.q_u_indices, self.codec.q_u_indices
        )


if __name__ == "__main__":
    unittest.main()
