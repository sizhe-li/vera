"""
Discrete model of cube orientations.

The cube's orientation is represented as a small discrete state capturing which
face is "up" and which face is aligned with the world x-axis (plus intermediate
45-degree yaw states). A directed graph is built over these states. `AllegroEnvOps`
uses this model to sample/define the cube's initial and goal orientations on reset
(map a discrete state to a `RotationMatrix`, find the nearest discrete state, walk
the neighbor graph for relative-yaw goals).

(The subgoal-sequencing planner that consumed this model lives in the excluded
planning code and is not part of this release.)
"""

from __future__ import annotations

import itertools
import logging
from collections import deque
from enum import Enum, auto

import networkx as nx
import numpy as np
from pydrake.all import RollPitchYaw, RotationMatrix

#############################
##### Discrete Planning #####
#############################

# We do discrete planning on a graph of cube orientations.
# The orientations of the cube can be described by a tuple of numbers

# Two numbers indicates a discrete state which is "aligned" to the world.
# The two numbes are the (z_face, x_face). By the z_face, we mean the face
# furthest on the z axis of the world frame. For the x_face, we mean the face
# furthest along the x axis of the world frame.

# Three numbers indicates a discrete state which is at a 45 degree
# misalignment from the world frame, but is flat on the palm. The three numbers
# are (z_face, x_face_minus_y, x_face_plus_y). By z_face, we mean the same as
# before. By x_face_minus_y and x_face_plus_y, we mean the two faces furthest
# along the world's x axis that are on the negative and positive sides of the
# y axis respectively.

# The flattened cube:
#      -----
#      | 5 |
#  -----------------
#  | 2 | 1 | 4 | 6 |
#  -----------------
#      | 3 |
#      -----
#
#    z
#    |
#    |
#    |-------- y
#   /
#  /
# x

# Neighbors are CCW when the key face is on the top.
NEIGHBORS = {
    1: (2, 3, 4, 5),
    2: (1, 5, 6, 3),
    3: (1, 2, 6, 4),
    4: (1, 3, 6, 5),
    5: (1, 4, 6, 2),
    6: (5, 4, 3, 2),
}


class Action(Enum):
    PITCH_PLUS_90 = auto()
    YAW_PLUS_45 = auto()
    YAW_MINUS_45 = auto()


ACTION_COSTS = {
    Action.PITCH_PLUS_90: 1,
    Action.YAW_PLUS_45: 1,
    Action.YAW_MINUS_45: 1,
}

ACTION_TO_ROTATION_MAP = {
    Action.PITCH_PLUS_90: RollPitchYaw(0, np.pi / 2, 0).ToRotationMatrix(),
    Action.YAW_PLUS_45: RollPitchYaw(0, 0, np.pi / 4).ToRotationMatrix(),
    Action.YAW_MINUS_45: RollPitchYaw(0, 0, -np.pi / 4).ToRotationMatrix(),
}

CubeDiscreteStateT = tuple[int, int] | tuple[int, int, int]


def get_actions_and_neighbors(
    discrete_state: CubeDiscreteStateT,
) -> dict[Action, CubeDiscreteStateT]:
    """Return a mapping from legal `Action` to the next discrete state."""
    ret = {}

    if len(discrete_state) == 2:
        z_face, x_face = discrete_state

        # Three legal actions: plus yaw, minus yaw, plus pitch
        z_neighbors = NEIGHBORS[z_face]
        x_index = z_neighbors.index(x_face)

        x_face_left = z_neighbors[(x_index - 1) % 4]
        x_face_right = z_neighbors[(x_index + 1) % 4]

        ret[Action.YAW_PLUS_45] = (z_face, x_face_left, x_face)
        ret[Action.YAW_MINUS_45] = (z_face, x_face, x_face_right)

        x_face_back = z_neighbors[(x_index + 2) % 4]
        ret[Action.PITCH_PLUS_90] = (x_face_back, z_face)
    elif len(discrete_state) == 3:
        z_face, x_face_minus_y, x_face_plus_y = discrete_state

        # Only two legal actions: plus yaw and minus yaw
        ret[Action.YAW_PLUS_45] = (z_face, x_face_minus_y)
        ret[Action.YAW_MINUS_45] = (z_face, x_face_plus_y)
    else:
        raise ValueError(f"Improper discrete state: {discrete_state}")
    return ret


class CubeDiscretePlanner:
    def __init__(self):
        """Build the discrete orientation graph and precompute state rotations."""
        self.log = logging.getLogger(self.__class__.__name__)
        self.start_state: CubeDiscreteStateT = (1, 2)
        graph = nx.DiGraph()

        # Construct the graph by exploring all reachable states from
        # `self.start_state` using `get_actions_and_neighbors`.
        queue = deque([self.start_state])
        visited = set()

        while queue:
            state = queue.popleft()
            if state in visited:
                continue
            visited.add(state)

            graph.add_node(state)
            for action, next_state in get_actions_and_neighbors(state).items():
                graph.add_node(next_state)
                graph.add_edge(
                    state,
                    next_state,
                    action=action,
                    action_cost=ACTION_COSTS[action],
                )
                if next_state not in visited:
                    queue.append(next_state)

        self.graph = graph

        # Assuming `self.start_state` corresponds to identity rotation, compute
        # the orientation of all discrete states.
        self.state_to_orientation: dict[CubeDiscreteStateT, RotationMatrix] = (
            {}
        )
        for node in self.graph.nodes:
            actions, _ = self.plan(self.start_state, node)
            R = RotationMatrix()
            for action in actions:
                R = ACTION_TO_ROTATION_MAP[action].multiply(R)
            self.state_to_orientation[node] = R

    def _rank_states_by_distance(
        self, R_WB: RotationMatrix, include_yaw_states: bool
    ) -> list[tuple[float, CubeDiscreteStateT]]:
        """Return all discrete states sorted by angle-axis distance to `R_WB`."""
        candidates: list[tuple[float, CubeDiscreteStateT]] = []
        R_BW = R_WB.inverse()
        for state, R_WD in self.state_to_orientation.items():
            if len(state) == 3 and not include_yaw_states:
                continue

            R_BD = R_BW.multiply(R_WD)
            angle = float(R_BD.ToAngleAxis().angle())
            candidates.append((angle, state))

        if not candidates:
            raise ValueError(
                "No discrete states available for nearest search."
            )

        # Deterministic ordering.
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates

    def plan(
        self, start_state: CubeDiscreteStateT, goal_state: CubeDiscreteStateT
    ) -> tuple[list[Action], list[CubeDiscreteStateT]]:
        path = nx.shortest_path(
            self.graph, start_state, goal_state, weight="action_cost"
        )

        actions: list[Action] = []
        for node_a, node_b in itertools.pairwise(path):
            actions.append(self.graph.edges[node_a, node_b]["action"])

        return actions, path

    def find_closest_discrete_state(
        self,
        R_WB: RotationMatrix,
        include_yaw_states: bool = False,
        num_states: int = 1,
    ) -> list[CubeDiscreteStateT]:
        """
        Find the closest discrete state(s) to R_WB.

        If include_yaw_states is set to True, then the 45 degree yaw states
        will be included in the nearest node search as well. Otherwise, only
        the standard cube orientations are included.

        Returns a list of the `num_states` closest discrete states.

        Frames:
        - W: World frame
        - B: Body frame of the cube
        - D: Body frame of a cube discrete state
        """
        if num_states <= 0:
            raise ValueError(f"num_states must be > 0, got {num_states}.")

        candidates = self._rank_states_by_distance(
            R_WB=R_WB, include_yaw_states=include_yaw_states
        )
        closest = [s for _, s in candidates[:num_states]]
        if len(closest) < num_states:
            raise ValueError(
                f"Requested {num_states} states, but only found"
                f" {len(closest)}."
            )

        return closest
