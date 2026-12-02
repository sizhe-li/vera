"""Trajectory utilities (vendored from ``crm.planning.post_processing``)."""

import numpy as np
from pydrake.all import PiecewisePolynomial


def resample(x_traj: PiecewisePolynomial, h: float) -> np.ndarray:
    """
    Sample a trajectory at uniform timestep ``h``.

    Returns an array of shape ``(n, dim)`` sampled at ``0, h, 2h, ...`` plus the
    trajectory end time. The trajectory must start at ``t = 0``.
    """
    assert np.allclose(x_traj.start_time(), 0)
    duration = x_traj.end_time()
    sample_times = np.arange(int(np.ceil(duration / h))) * h
    sample_times = np.hstack([sample_times, [duration]])
    return np.array([x_traj.value(t).squeeze() for t in sample_times])
