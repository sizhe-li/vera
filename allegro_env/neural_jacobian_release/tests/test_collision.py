"""Tests for the Drake-native collision checker.

Run with:

    python -m pytest --pyargs neural_jacobian_release.tests.test_collision
"""

import unittest

import numpy as np

from neural_jacobian_release.common.collision import (
    CollisionType,
    DrakeCollisionChecker,
)
from neural_jacobian_release.common.q_codec import QCodec
from neural_jacobian_release.tests.allegro_station import (
    MODEL_NAMES,
    make_allegro_station,
)


class DrakeCollisionCheckerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.station, cls.plant, cls.scene_graph = make_allegro_station()
        cls.codec = QCodec(cls.plant, MODEL_NAMES)
        cls.checker = DrakeCollisionChecker(
            cls.station, cls.plant, cls.scene_graph, cls.codec
        )

    def test_has_collisions_returns_bool(self) -> None:
        q = np.zeros(self.codec.q_dim)
        # Unit quaternion for the cube's floating joint.
        q[self.codec.q_u_indices[0]] = 1.0
        result = self.checker.has_collisions(q)
        self.assertIsInstance(result, bool)

    def test_pair_classification_runs(self) -> None:
        # The geometry-name lookup should return a (possibly empty) list of
        # GeometryIds for an existing proximity geometry name.
        inspector = self.scene_graph.model_inspector()
        a_name = inspector.GetName(
            next(iter(inspector.GetAllGeometryIds()))
        )
        gids = self.checker.geometry_name_to_geometry_ids(a_name)
        self.assertIsInstance(gids, list)

    def test_collision_type_enum(self) -> None:
        # Sanity: the enum the ops rely on exists.
        self.assertTrue(hasattr(CollisionType, "ROBOT_OBJECT"))


if __name__ == "__main__":
    unittest.main()
