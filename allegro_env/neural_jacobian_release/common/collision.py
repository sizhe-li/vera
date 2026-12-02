"""
Drake-native collision queries.

Self-contained replacement for the qsim-based ``crm.collision_free.collision``
helpers. A :class:`DrakeCollisionChecker` owns a scratch context of the env's
diagram (``MultibodyPlant`` + ``SceneGraph``) and answers signed-distance /
collision queries at arbitrary configurations ``q`` without disturbing the live
simulation context.

Geometry pairs are classified by mapping
``GeometryId -> FrameId -> Body -> ModelInstanceIndex`` and checking whether the
owning model instance is a robot (actuated), object (unactuated with positions),
or environment (welded / zero positions).
"""

from enum import Enum, auto

import numpy.typing as npt
from pydrake.all import (
    Diagram,
    GeometryId,
    MultibodyPlant,
    Role,
    SceneGraph,
)

from neural_jacobian_release.common.q_codec import QCodec


class CollisionType(Enum):
    """High-level category for a pairwise interaction."""

    ROBOT_ROBOT = auto()
    ROBOT_OBJECT = auto()
    ROBOT_ENVIRONMENT = auto()
    OBJECT_OBJECT = auto()
    OBJECT_ENVIRONMENT = auto()
    ENVIRONMENT_ENVIRONMENT = auto()


class DrakeCollisionChecker:
    """
    Signed-distance / collision queries on a scratch context.

    Args:
    ----
        diagram: The env diagram containing ``plant`` and ``scene_graph``.
        plant: The ``MultibodyPlant``.
        scene_graph: The ``SceneGraph``.
        codec: A :class:`QCodec` defining the flat ``q`` layout.
    """

    def __init__(
        self,
        diagram: Diagram,
        plant: MultibodyPlant,
        scene_graph: SceneGraph,
        codec: QCodec,
    ) -> None:
        self._plant = plant
        self._scene_graph = scene_graph
        self._codec = codec

        # Scratch context, independent of the live simulation context.
        self._context = diagram.CreateDefaultContext()
        self._plant_context = plant.GetMyContextFromRoot(self._context)
        self._sg_context = scene_graph.GetMyContextFromRoot(self._context)

        self._inspector = scene_graph.model_inspector()

        # Precompute model-instance -> kind sets for pair classification.
        self._robot_models = set()
        self._object_models = set()
        self._environment_models = set()
        for name in codec.model_names:
            model_instance = plant.GetModelInstanceByName(name)
            if name in codec.robot_names:
                self._robot_models.add(model_instance)
            elif plant.num_positions(model_instance) > 0:
                self._object_models.add(model_instance)
            else:
                self._environment_models.add(model_instance)

        self._model_instances = {
            name: plant.GetModelInstanceByName(name)
            for name in codec.model_names
        }

    # ------------------------------------------------------------------ #
    # Position helpers
    # ------------------------------------------------------------------ #
    def _set_positions(self, q: npt.NDArray) -> None:
        q_dict = self._codec.q_dict_from_vec(q)
        for name in self._codec.model_names:
            self._plant.SetPositions(
                self._plant_context,
                self._model_instances[name],
                q_dict[name],
            )

    def _query_object(self):
        return self._scene_graph.get_query_output_port().Eval(self._sg_context)

    # ------------------------------------------------------------------ #
    # Geometry classification
    # ------------------------------------------------------------------ #
    def _geometry_id_to_kind(self, geometry_id: GeometryId) -> str:
        f_id = self._inspector.GetFrameId(geometry_id)
        model_idx = self._plant.GetBodyFromFrameId(f_id).model_instance()
        if model_idx in self._robot_models:
            return "robot"
        if model_idx in self._object_models:
            return "object"
        return "environment"

    def geometry_id_pair_to_collision_type(
        self, geometry_id_pair: tuple[GeometryId, GeometryId]
    ) -> CollisionType:
        """Classify a ``GeometryId`` pair into a :class:`CollisionType`."""
        kind_0 = self._geometry_id_to_kind(geometry_id_pair[0])
        kind_1 = self._geometry_id_to_kind(geometry_id_pair[1])
        sorted_kind_pair = tuple(sorted((kind_0, kind_1)))
        match sorted_kind_pair:
            case ("robot", "robot"):
                return CollisionType.ROBOT_ROBOT
            case ("object", "robot"):
                return CollisionType.ROBOT_OBJECT
            case ("environment", "robot"):
                return CollisionType.ROBOT_ENVIRONMENT
            case ("object", "object"):
                return CollisionType.OBJECT_OBJECT
            case ("environment", "object"):
                return CollisionType.OBJECT_ENVIRONMENT
            case ("environment", "environment"):
                return CollisionType.ENVIRONMENT_ENVIRONMENT
            case _:
                raise ValueError(
                    f"Unhandled model kind pair: {sorted_kind_pair}"
                )

    def geometry_name_to_geometry_ids(
        self, geometry_name: str
    ) -> list[GeometryId]:
        """Return proximity ``GeometryId``s whose name matches ``geometry_name``."""
        matches = []
        for frame_id in self._inspector.GetAllFrameIds():
            for gid in self._inspector.GetGeometries(frame_id, Role.kProximity):
                if self._inspector.GetName(gid) == geometry_name:
                    matches.append(gid)
        return matches

    # ------------------------------------------------------------------ #
    # Collision query
    # ------------------------------------------------------------------ #
    def has_collisions(
        self,
        q: npt.NDArray,
        is_pair_relevant_fn=None,
        distance: float = 0.0,
    ) -> bool:
        """
        Return whether any (relevant) geometry pair is within ``distance``.

        If ``is_pair_relevant_fn`` is ``None``, any close pair counts.
        """
        self._set_positions(q)
        sdps = self._query_object().ComputeSignedDistancePairwiseClosestPoints(
            distance
        )
        if is_pair_relevant_fn is None:
            return len(sdps) > 0
        return any(
            is_pair_relevant_fn((sdp.id_A, sdp.id_B)) for sdp in sdps
        )
