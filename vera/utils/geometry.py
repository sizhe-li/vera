from typing import Tuple

import torch
from einops import einsum
from jaxtyping import Float
from torch import Tensor


def homogenize_points(points: Float[Tensor, "*batch n"]) -> Float[Tensor, "*batch n+1"]:
    """Convert batched points (xyz) to (xyz1)."""
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def transform_world2cam(
    homogeneous_world_xyz: Float[Tensor, "*#batch 4"],
    cam2world: Float[Tensor, "*#batch 4 4"],
) -> Float[Tensor, "*batch 4"]:
    """Transform points from world coordinates to camera coordinates."""
    world2cam = torch.inverse(cam2world)
    return transform_rigid(homogeneous_world_xyz, world2cam)


def transform_rigid(
    homogeneous_xyz: Float[Tensor, "*#batch 4"],
    transformation: Float[Tensor, "*#batch 4 4"],
) -> torch.Tensor:
    """Apply a rigid-body transformation to points or vectors."""
    return einsum(transformation, homogeneous_xyz, "... i j, ... j -> ... i")


def project_camera_points(
    xyz_cam_hom: torch.Tensor,
    intrinsics: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Projects homogenized 3D points xyz_cam_hom in camera coordinates
    to pixel coordinates.

    Args:
        xyz_cam_hom: 3D points of shape (..., 4)
        intrinsics: camera intrinscics of shape (..., 3, 3)

    Returns:
        xy: homogeneous pixel coordinates of shape (..., 3) (final coordinate is 1)
    """
    xyw = torch.einsum("...ij,...j->...i", intrinsics, xyz_cam_hom[..., :3])
    z = xyw[..., -1:]
    xyw = xyw / (z + 1e-9)  # z-divide
    return xyw[..., :3], z


def project_world_coords_to_camera(
    coords_3d_world: Float[Tensor, "B N 3"],
    cam2world: Float[Tensor, "B 4 4"],
    intrinsics: Float[Tensor, "B 3 3"],
) -> Float[Tensor, "B N 2"]:
    c3d_world_hom = homogenize_points(coords_3d_world)
    c3d_cam_hom = transform_world2cam(c3d_world_hom, cam2world[..., None, :, :])
    c2d_cam, depth = project_camera_points(c3d_cam_hom, intrinsics.unsqueeze(1))

    return c2d_cam[..., :2]


def denormalize_intrinsics(
    intrinsics: Float[Tensor, "B 3 3"],
    width: int,
    height: int,
) -> Float[Tensor, "*B 3 3"]:
    """Denormalize intrinsics to the original image size.

    Args:
        intrinsics: The intrinsics to denormalize.
        image_size: The image size to denormalize to.
    """
    intrinsics = intrinsics.clone()
    intrinsics[..., 0, :] *= width
    intrinsics[..., 1, :] *= height

    return intrinsics
