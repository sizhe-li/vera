"""Shared constants and small geometry helpers for Allegro cube planning."""

import numpy as np
from pydrake.math import RotationMatrix

#################
### Constants ###
#################

CUBE_SIDE_LENGTH = 0.06
SPHERE_RADIUS = 0.015

Q_U_X_CENTER = 0.065
Q_U_Y_CENTER = 0.0


Q_A_LB = np.deg2rad(
    [
        -30.0,
        0.0,
        0.0,
        0.0,
        -30.0,
        0.0,
        0.0,
        0.0,
        -30.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)
Q_A_UB = np.deg2rad(
    [
        30.0,
        90.0,
        90.0,
        90.0,
        30.0,
        90.0,
        90.0,
        90.0,
        30.0,
        90.0,
        90.0,
        90.0,
        90.0,
        180.0,
        90.0,
        90.0,
    ]
)

#########################
### Utility functions ###
#########################


def calc_goal_z_W(R_WG: RotationMatrix) -> float:
    """
    Compute the cube center height when the lowest corner touches the palm.

    Given a cube orientation `R_WG` (cube frame to world), this returns the z
    coordinate of the cube center such that the lowest cube corner lies on the
    palm surface (assumed planar at a fixed world-frame z).
    """
    palm_z_w = 0.011  # height of the palm surface in world frame.
    half_e = 0.03  # half of edge length

    p_CornersB = []
    for i in [1, -1]:
        for j in [1, -1]:
            for k in [1, -1]:
                p_CornersB.append(
                    np.array([i * half_e, j * half_e, k * half_e])
                )
    p_CornersB = np.array(p_CornersB)

    p_CornersW = R_WG.multiply(p_CornersB.T).T

    return -np.min(p_CornersW[:, 2]) + palm_z_w
