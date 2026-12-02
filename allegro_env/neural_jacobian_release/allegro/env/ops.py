from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from pydrake.all import (
    AngleAxis,
    GeometryId,
    Quaternion,
    RotationMatrix,
    UniformlyRandomQuaternion,
)
from pydrake.common import RandomGenerator

from neural_jacobian_release.allegro.env.cube_discrete_planner import (
    NEIGHBORS,
    Action,
    CubeDiscretePlanner,
    get_actions_and_neighbors,
)
from neural_jacobian_release.allegro.env.cube_utils import (
    calc_goal_z_W,
)
from neural_jacobian_release.common.collision import (
    CollisionType,
    DrakeCollisionChecker,
)

DISCRETE_STATES_SORTED = sorted(
    [(k, v) for k, v_set in NEIGHBORS.items() for v in v_set]
)


# Discrete states, sorted:
# [
#   (1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 3), (2, 5), (2, 6), (3, 1),
#   (3, 2), (3, 4), (3, 6), (4, 1), (4, 3), (4, 5), (4, 6), (5, 1), (5, 2),
#   (5, 4), (5, 6), (6, 2), (6, 3), (6, 4), (6, 5)
# ]


@dataclass
class AllegroEnvOps:
    # Initialization
    q_u_init_xy_lb: npt.NDArray
    q_u_init_xy_ub: npt.NDArray
    q_u_init_discrete_state_lb: tuple[int, int]
    q_u_init_discrete_state_ub: tuple[int, int]
    q_u_init_additional_yaw_lb: float
    q_u_init_additional_yaw_ub: float

    q_u_goal_xy_lb: npt.NDArray
    q_u_goal_xy_ub: npt.NDArray
    q_u_goal_discrete_state_lb: tuple[int, int]
    q_u_goal_discrete_state_ub: tuple[int, int]
    q_u_goal_additional_yaw_lb: float
    q_u_goal_additional_yaw_ub: float
    q_u_goal_additional_angle_lb: float
    q_u_goal_additional_angle_ub: float

    q_a_init_lb: npt.NDArray
    q_a_init_ub: npt.NDArray

    # Joint limits
    q_u_xyz_lb: npt.NDArray
    q_u_xyz_ub: npt.NDArray
    q_a_lb: npt.NDArray
    q_a_ub: npt.NDArray

    env_goal_threshold: float

    q_u_goal_discrete_state_mode: str = "absolute"

    # Constants
    q_u_z: float = 0.041
    z_buffer: float = 0.1

    # Caches

    # For general collision detection queries
    collision_checker: DrakeCollisionChecker = field(
        default=None, init=False, repr=False
    )
    _pair_relevant_cache: dict[tuple[GeometryId, GeometryId], bool] = field(
        default_factory=dict, init=False, repr=False
    )
    _irrelevant_geometry_ids_cache: set[GeometryId] | None = field(
        default=None, init=False, repr=False
    )

    _discrete_planner: CubeDiscretePlanner = field(
        default_factory=lambda: CubeDiscretePlanner(),
        init=False,
        repr=False,
    )
    _last_sampled_q_u_init_discrete_state: tuple[int, int] | None = field(
        default=None, init=False, repr=False
    )

    #######
    ### Helpers
    #######

    def __post_init__(self) -> None:
        """Docstring"""
        valid_modes = {
            "absolute",
            "relative_plus_minus_ninety_yaw_from_start",
            "relative_plus_ninety_yaw_from_start",
            "relative_minus_ninety_yaw_from_start",
        }
        if self.q_u_goal_discrete_state_mode not in valid_modes:
            raise ValueError(
                "Invalid q_u_goal_discrete_state_mode:"
                f" {self.q_u_goal_discrete_state_mode}. Expected one of"
                f" {sorted(valid_modes)}."
            )

    def calc_q_u_distance(
        self, q_u_0: npt.NDArray, q_u_1: npt.NDArray
    ) -> float:
        q_u_0_quat_wxyz = q_u_0[:4]
        q_u_0_xyz = q_u_0[4:]

        q_u_1_quat_wxyz = q_u_1[:4]
        q_u_1_xyz = q_u_1[4:]

        # Angular component
        q_u_0_quat = Quaternion(
            q_u_0_quat_wxyz / np.linalg.norm(q_u_0_quat_wxyz)
        )
        q_u_1_quat = Quaternion(
            q_u_1_quat_wxyz / np.linalg.norm(q_u_1_quat_wxyz)
        )
        diff_quat = q_u_0_quat.multiply(q_u_1_quat.inverse())
        angular_distance = AngleAxis(diff_quat).angle()

        # Translation component
        translation_distance = np.linalg.norm(q_u_0_xyz - q_u_1_xyz)

        w_angular = 0.5
        w_translation = 1 - w_angular

        return (
            angular_distance * w_angular + translation_distance * w_translation
        )

    def sample_discrete_state(
        self,
        lb: tuple[int, int],
        ub: tuple[int, int],
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        l_index = DISCRETE_STATES_SORTED.index(lb)
        u_index = DISCRETE_STATES_SORTED.index(ub)
        assert l_index <= u_index

        sampled_index = rng.integers(low=l_index, high=u_index, endpoint=True)
        return DISCRETE_STATES_SORTED[sampled_index]

    def _get_aligned_discrete_state_from_q_u(
        self, q_u: npt.NDArray
    ) -> tuple[int, int]:
        R_WB = RotationMatrix(Quaternion(q_u[:4]))
        [discrete_state] = self._discrete_planner.find_closest_discrete_state(
            R_WB=R_WB, include_yaw_states=False, num_states=1
        )
        if len(discrete_state) != 2:
            raise RuntimeError(
                "Closest aligned discrete state is expected to have 2 entries,"
                f" got {discrete_state}."
            )
        return (int(discrete_state[0]), int(discrete_state[1]))

    def _sample_relative_goal_discrete_state(
        self,
        start_discrete_state: tuple[int, int],
        mode: str,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        if mode == "relative_plus_ninety_yaw_from_start":
            yaw_action = Action.YAW_PLUS_45
        elif mode == "relative_minus_ninety_yaw_from_start":
            yaw_action = Action.YAW_MINUS_45
        elif mode == "relative_plus_minus_ninety_yaw_from_start":
            sign = int(rng.choice((-1, 1)))
            yaw_action = (
                Action.YAW_PLUS_45 if sign > 0 else Action.YAW_MINUS_45
            )
        else:
            raise RuntimeError(
                "Expected a relative q_u_goal_discrete_state_mode, got"
                f" {mode}."
            )

        state_plus_minus_45 = get_actions_and_neighbors(start_discrete_state)[
            yaw_action
        ]
        state_plus_minus_90 = get_actions_and_neighbors(state_plus_minus_45)[
            yaw_action
        ]
        if len(state_plus_minus_90) != 2:
            raise RuntimeError(
                "Relative +/-90deg yaw should produce an aligned discrete"
                f" state, got {state_plus_minus_90}."
            )
        return (int(state_plus_minus_90[0]), int(state_plus_minus_90[1]))

    def _get_irrelevant_geometry_ids(self) -> set[GeometryId]:
        # Cache hit
        if self._irrelevant_geometry_ids_cache is not None:
            return self._irrelevant_geometry_ids_cache

        # Exclude collisions between the palm and cube
        palm_collision_names = [
            "allegro_hand_right::hand_root_fixed_joint_lump__palm_link_collision_1",  # Palm
            "allegro_hand_right::hand_root_fixed_joint_lump__palm_link_collision_2",  # Palm
            "allegro_hand_right::hand_root_fixed_joint_lump__palm_link_collision_3",  # Palm
            # "allegro_hand_right::link_0_collision_1", # Base of finger
            # "allegro_hand_right::link_4_collision_1", # Base of finger
            # "allegro_hand_right::link_8_collision_1", # Base of finger
        ]

        irrelevant_geometry_ids: set[GeometryId] = set()
        for name in palm_collision_names:
            # Fail fast: if there is not exactly one irrelevant geometry id,
            # there is something wrong with the code or my assumptions.
            [irrelevant_geometry_id] = (
                self.collision_checker.geometry_name_to_geometry_ids(name)
            )
            irrelevant_geometry_ids.add(irrelevant_geometry_id)

        # Cache result
        self._irrelevant_geometry_ids_cache = irrelevant_geometry_ids

        return irrelevant_geometry_ids

    def is_pair_relevant(
        self,
        geometry_id_pair: tuple[GeometryId, GeometryId],
    ) -> bool:
        if geometry_id_pair not in self._pair_relevant_cache:
            relevant = (
                self.collision_checker.geometry_id_pair_to_collision_type(
                    geometry_id_pair
                )
                == CollisionType.ROBOT_OBJECT
            )
            if relevant:
                irrelevant_geometry_ids = self._get_irrelevant_geometry_ids()
                if (
                    geometry_id_pair[0] in irrelevant_geometry_ids
                    or geometry_id_pair[1] in irrelevant_geometry_ids
                ):
                    relevant = False

            self._pair_relevant_cache[geometry_id_pair] = relevant
        return self._pair_relevant_cache[geometry_id_pair]

    #######
    ### EnvOps interface
    #######

    def sample_q_u_initial(self, rng: np.random.Generator) -> npt.NDArray:
        # Sample xy
        q_u_xy = rng.uniform(low=self.q_u_init_xy_lb, high=self.q_u_init_xy_ub)

        # Sample discrete cube orientation.
        discrete_state = self.sample_discrete_state(
            lb=self.q_u_init_discrete_state_lb,
            ub=self.q_u_init_discrete_state_ub,
            rng=rng,
        )
        self._last_sampled_q_u_init_discrete_state = discrete_state
        R_WD = self._discrete_planner.state_to_orientation[discrete_state]

        # Sample additional yaw
        q_u_theta = rng.uniform(
            low=self.q_u_init_additional_yaw_lb,
            high=self.q_u_init_additional_yaw_ub,
        )
        # World-frame yaw (left-multiply).
        R_WY = RotationMatrix.MakeZRotation(q_u_theta)

        # Combine
        R_WB = R_WY @ R_WD
        q_u_xyz = np.array([q_u_xy[0], q_u_xy[1], calc_goal_z_W(R_WB)])
        q_u_quat_wxyz = R_WB.ToQuaternion().wxyz()
        return np.concatenate((q_u_quat_wxyz, q_u_xyz))

    def sample_q_u_goal(
        self,
        rng: np.random.Generator,
        q_u_initial: npt.NDArray | None = None,
    ) -> npt.NDArray:
        # Sample a discrete cube orientation (used as the "closest" state for
        # the discrete planner) then apply a continuous perturbation bounded
        # in angle.
        if self.q_u_goal_discrete_state_mode == "absolute":
            discrete_state = self.sample_discrete_state(
                lb=self.q_u_goal_discrete_state_lb,
                ub=self.q_u_goal_discrete_state_ub,
                rng=rng,
            )
        else:
            if q_u_initial is not None:
                start_discrete_state = (
                    self._get_aligned_discrete_state_from_q_u(q_u=q_u_initial)
                )
            elif self._last_sampled_q_u_init_discrete_state is not None:
                start_discrete_state = (
                    self._last_sampled_q_u_init_discrete_state
                )
            else:
                start_discrete_state = self.sample_discrete_state(
                    lb=self.q_u_init_discrete_state_lb,
                    ub=self.q_u_init_discrete_state_ub,
                    rng=rng,
                )
            self._last_sampled_q_u_init_discrete_state = start_discrete_state
            discrete_state = self._sample_relative_goal_discrete_state(
                start_discrete_state=start_discrete_state,
                mode=self.q_u_goal_discrete_state_mode,
                rng=rng,
            )
        R_WD = self._discrete_planner.state_to_orientation[discrete_state]

        # Sample additional yaw
        if self.q_u_goal_additional_yaw_lb == self.q_u_goal_additional_yaw_ub:
            q_u_theta = float(self.q_u_goal_additional_yaw_lb)
        else:
            q_u_theta = float(
                rng.uniform(
                    low=self.q_u_goal_additional_yaw_lb,
                    high=self.q_u_goal_additional_yaw_ub,
                )
            )
        # World-frame yaw (left-multiply).
        R_WY = RotationMatrix.MakeZRotation(q_u_theta)

        # Random relative rotation (Drake uniform quaternion), rejection-sampled
        # to keep the relative angle within configured bounds.
        if (
            self.q_u_goal_additional_angle_lb
            == self.q_u_goal_additional_angle_ub
        ) and self.q_u_goal_additional_angle_lb == 0.0:
            Q_YG = Quaternion(w=1.0, x=0.0, y=0.0, z=0.0)
        else:
            rng_drake = RandomGenerator(rng.integers(low=0, high=2**31 - 1))
            for _ in range(100):
                Q_YG = UniformlyRandomQuaternion(rng_drake)
                angle = AngleAxis(Q_YG).angle()
                if (
                    self.q_u_goal_additional_angle_lb
                    <= angle
                    <= self.q_u_goal_additional_angle_ub
                ):
                    break
            else:
                raise RuntimeError(
                    "Failed to sample a random goal perturbation quaternion"
                    " within angle bounds"
                    f" [{self.q_u_goal_additional_angle_lb},"
                    f" {self.q_u_goal_additional_angle_ub}]."
                )

        R_YG = RotationMatrix(Q_YG)
        R_WG = R_WY.multiply(R_WD).multiply(R_YG)

        # Translation: sample (x, y) within bounds; set z to keep the cube
        # above the palm for the sampled orientation.
        q_u_xy = rng.uniform(low=self.q_u_goal_xy_lb, high=self.q_u_goal_xy_ub)
        q_u_xy = np.asarray(q_u_xy, dtype=float).copy()
        q_u_z = calc_goal_z_W(R_WG)

        q_u_quat_wxyz = R_WG.ToQuaternion().wxyz()

        # Normalize
        for _ in range(2):
            q_u_quat_wxyz = np.asarray(q_u_quat_wxyz, dtype=float)
            quat_norm_sq = float(q_u_quat_wxyz @ q_u_quat_wxyz)
            quat_norm = float(np.sqrt(quat_norm_sq))
            q_u_quat_wxyz = q_u_quat_wxyz / quat_norm

        return np.concatenate((q_u_quat_wxyz, q_u_xy, [q_u_z]))

    def sample_q_a_initial(self, rng: np.random.Generator) -> npt.NDArray:
        return rng.uniform(low=self.q_a_init_lb, high=self.q_a_init_ub)

    def q_u_within_bounds(self, q_u: npt.NDArray) -> bool:
        # We allow any orientation, so only check xyz
        q_u_xyz = q_u[4:]
        return np.all(self.q_u_xyz_lb <= q_u_xyz) and np.all(
            q_u_xyz <= self.q_u_xyz_ub
        )

    def q_a_within_bounds(self, q_a: npt.NDArray) -> bool:
        return np.all(self.q_a_lb <= q_a) and np.all(q_a <= self.q_a_ub)

    def q_u_close_to_goal(
        self, q_u: npt.NDArray, q_u_goal: npt.NDArray
    ) -> bool:
        """Returns whether the q_u is close to the goal, using the env's goal threshold."""
        return (
            self.calc_q_u_distance(q_u_0=q_u, q_u_1=q_u_goal)
            < self.env_goal_threshold
        )

    def has_collisions(self, q: npt.NDArray) -> bool:
        return self.collision_checker.has_collisions(
            q=q,
            is_pair_relevant_fn=self.is_pair_relevant,
            distance=0.0,
        )
