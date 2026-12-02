"""
Drake-native configuration-vector (``q``) codec.

Replaces the quasistatic-simulator (qsim) bookkeeping that the envs previously
relied on for: the flat configuration dimension, the actuated/unactuated
(``q_a`` / ``q_u``) index split, and packing/unpacking between a flat ``q`` and a
per-model-instance dict.

The codec derives everything from a Drake ``MultibodyPlant`` plus an ordered list
of model-instance names. It defines a *fresh, self-consistent* ``q`` ordering:
``q`` is the concatenation, in ``model_names`` order, of each model's Drake
positions. (This ordering is internal to the env; it intentionally does not match
qsim's ordering.)
"""

import numpy as np
import numpy.typing as npt
from pydrake.all import MultibodyPlant


def split_actuated_and_unactuated_models(
    plant: MultibodyPlant, model_names: list[str]
) -> tuple[list[str], list[str]]:
    """
    Split models into ``(robot_names, object_names)`` based on actuation.

    A model is a robot if it has at least one actuated joint; otherwise it is
    treated as an unactuated "object".
    """
    robot_names: list[str] = []
    object_names: list[str] = []
    for model_name in model_names:
        model_instance = plant.GetModelInstanceByName(model_name)
        if len(plant.GetActuatedJointIndices(model_instance)) > 0:
            robot_names.append(model_name)
        else:
            object_names.append(model_name)
    return robot_names, object_names


class QCodec:
    """
    Maps between a flat configuration vector ``q`` and per-model positions.

    Args:
    ----
        plant: The Drake ``MultibodyPlant`` describing the system.
        model_names: model-instance names that make up ``q``. The flat
            ``q`` follows the order of the plant.
    """

    def __init__(self, plant: MultibodyPlant, model_names: list[str]) -> None:
        self.model_names = list(model_names)
        self.robot_names, self.object_names = (
            split_actuated_and_unactuated_models(plant, self.model_names)
        )

        self._slices: dict[str, slice] = {}
        q_a_indices: list[int] = []
        q_u_indices: list[int] = []
        offset = 0

        # Order models by their Drake model-instance index so the flat q
        # follows the plant's natural position ordering.
        self.model_names = [
            name
            for _, name in sorted(
                (plant.GetModelInstanceByName(name), name)
                for name in self.model_names
            )
        ]

        q_dummy = np.arange(plant.num_positions())
        for name in self.model_names:
            model_instance = plant.GetModelInstanceByName(name)
            n = plant.num_positions(model_instance)
            indices = plant.GetPositionsFromArray(
                model_instance, q_dummy
            ).astype(int)
            self._slices[name] = indices
            if name in self.robot_names:
                q_a_indices.extend(indices)
            else:
                q_u_indices.extend(indices)
            offset += n

        self.q_dim = offset
        self.q_a_indices = np.array(q_a_indices, dtype=int)
        self.q_u_indices = np.array(q_u_indices, dtype=int)
        self.q_a_dim = int(self.q_a_indices.shape[0])
        self.q_u_dim = int(self.q_u_indices.shape[0])

    def q_dict_from_vec(self, q: npt.NDArray) -> dict[str, npt.NDArray]:
        """Split a flat ``q`` into ``{model_name: positions}``."""
        q = np.asarray(q)
        assert q.shape == (self.q_dim,), (q.shape, self.q_dim)
        return {
            name: np.array(q[self._slices[name]]) for name in self.model_names
        }

    def q_vec_from_dict(self, q_dict: dict[str, npt.NDArray]) -> npt.NDArray:
        """Assemble a flat ``q`` from ``{model_name: positions}``.

        Scatters each model's positions into the plant's global position
        indices (the inverse of ``q_dict_from_vec``).
        """
        q = np.zeros(self.q_dim)
        for name in self.model_names:
            q[self._slices[name]] = np.asarray(q_dict[name]).reshape(-1)
        return q
