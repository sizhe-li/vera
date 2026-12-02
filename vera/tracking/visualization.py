"""Point-grid helpers and the 2D colour map, from AllTracker's utilities."""
from pathlib import Path

import numpy as np
import torch

COLORMAP_FILE = str(Path(__file__).parent / "bremm.png")


def meshgrid2d(B, Y, X, stack=False, norm=False, device="cuda", on_chans=False):
    # returns a meshgrid sized B x Y x X

    grid_y = torch.linspace(0.0, Y - 1, Y, device=torch.device(device))
    grid_y = torch.reshape(grid_y, [1, Y, 1])
    grid_y = grid_y.repeat(B, 1, X)

    grid_x = torch.linspace(0.0, X - 1, X, device=torch.device(device))
    grid_x = torch.reshape(grid_x, [1, 1, X])
    grid_x = grid_x.repeat(B, Y, 1)

    if norm:
        grid_y, grid_x = normalize_grid2d(grid_y, grid_x, Y, X)

    if stack:
        # note we stack in xy order
        # (see https://pytorch.org/docs/stable/nn.functional.html#torch.nn.functional.grid_sample)
        if on_chans:
            grid = torch.stack([grid_x, grid_y], dim=1)
        else:
            grid = torch.stack([grid_x, grid_y], dim=-1)
        return grid
    else:
        return grid_y, grid_x


def gridcloud2d(B, Y, X, norm=False, device: str | torch.device = "cuda"):
    # we want to sample for each location in the grid
    grid_y, grid_x = meshgrid2d(B, Y, X, norm=norm, device=device)
    x = torch.reshape(grid_x, [B, -1])
    y = torch.reshape(grid_y, [B, -1])
    # these are B x N
    xy = torch.stack([x, y], dim=2)
    # this is B x N x 2
    return xy


class ColorMap2d:
    def __init__(self, filename=None):
        import matplotlib.pyplot as plt

        self._colormap_file = filename or COLORMAP_FILE
        self._img = (plt.imread(self._colormap_file) * 255).astype(np.uint8)

        self._height = self._img.shape[0]
        self._width = self._img.shape[1]

    def __call__(self, X):
        assert len(X.shape) == 2
        output = np.zeros((X.shape[0], 3), dtype=np.uint8)
        for i in range(X.shape[0]):
            x, y = X[i, :]
            xp = int((self._width - 1) * x)
            yp = int((self._height - 1) * y)
            xp = np.clip(xp, 0, self._width - 1)
            yp = np.clip(yp, 0, self._height - 1)
            output[i, :] = self._img[yp, xp]
        return output
