import numpy as np
from pydrake.geometry import RenderLabel, Role, SceneGraph, SceneGraphInspector
from pydrake.math import RigidTransform
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import RigidBody
from pydrake.systems.framework import Context
from pydrake.systems.sensors import CameraInfo


def build_label_to_body_map(
    scene_graph: SceneGraph,
    plant: MultibodyPlant,
) -> dict[int, RigidBody]:
    """
    Build a mapping from RenderLabel integer values to RigidBody objects.

    Returns a dict mapping RenderLabel integer values (as shown in the label image)
    to the MultibodyPlant RigidBody that owns the geometry with that label.

    Only geometries with the Perception role are considered. Reserved labels
    (kEmpty, kDoNotRender, kDontCare, kUnspecified) are ignored. Geometries
    anchored to the world frame are ignored.

    Args:
    ----
        scene_graph: The SceneGraph containing geometries.
        plant: The MultibodyPlant containing bodies.

    Returns:
    -------
        Dictionary mapping RenderLabel integer values to RigidBody objects.

    """
    inspector: SceneGraphInspector = scene_graph.model_inspector()

    # Reserved RenderLabel values (compare numerically against label images).
    reserved = {
        int(RenderLabel.kEmpty),
        int(RenderLabel.kDoNotRender),
        int(RenderLabel.kDontCare),
        int(RenderLabel.kUnspecified),
    }

    world_fid = inspector.world_frame_id()
    label_to_body: dict[int, RigidBody] = {}

    # Iterate all Perception-role geometries.
    for g_id in inspector.GetAllGeometryIds(Role.kPerception):
        # Perception properties may be absent on some geometries.
        props = inspector.GetPerceptionProperties(g_id)
        if props is None:
            continue
        # The conventional label key is (group="label", name="id").
        if not props.HasProperty("label", "id"):
            continue

        label_obj: RenderLabel = props.GetProperty("label", "id")
        label_val = int(label_obj)
        if label_val in reserved:
            continue

        # Map geometry → frame → body.
        frame_id = inspector.GetFrameId(g_id)
        if frame_id == world_fid:
            continue  # anchored geometry; skip

        body = plant.GetBodyFromFrameId(frame_id)
        if body is None:
            continue

        # If multiple geometries share the same label, the last one wins.
        label_to_body[label_val] = body

    return label_to_body


def calculate_analytical_optical_flow(
    *,
    plant: MultibodyPlant,
    plant_context: Context,
    scene_graph: SceneGraph,
    camera_info: CameraInfo,
    X_WC: RigidTransform,  # pose of the camera C in world W
    depth_image: np.ndarray,  # (H,W) or (H,W,1), float32, Z = p_C.z
    label_image: np.ndarray,  # (H,W) or (H,W,1), int (ImageLabel16I)
    camera_body: (
        RigidBody | None
    ) = None,  # body for the camera; if None, assumes zero velocity (which is the usual case)
) -> np.ndarray:
    """
    Calculate vectorized dense optical flow for a perspective camera.

    Uses Drake semantics:
      - depth image stores Z = p_C.z (not range).
      - label image stores RenderLabel values per pixel.

    Args:
    ----
        plant: The MultibodyPlant containing the bodies.
        plant_context: The plant context for evaluating poses and velocities.
        scene_graph: The SceneGraph containing geometries.
        camera_info: Camera intrinsic information.
        X_WC: Pose of the camera C in world W.
        depth_image: Depth image as (H,W) or (H,W,1), float32, Z = p_C.z.
        label_image: Label image as (H,W) or (H,W,1), int (ImageLabel16I).
        camera_body: Body for the camera; if None, assumes zero twist.

    Returns:
    -------
        Optical flow array of shape (H, W, 2) with (u_dot, v_dot).

    """
    label_to_body = build_label_to_body_map(scene_graph, plant)

    H, W = camera_info.height(), camera_info.width()
    K = camera_info.intrinsic_matrix()  # 3x3
    K_inv = np.linalg.inv(K)
    fx, fy = K[0, 0], K[1, 1]

    # Ensure shapes are (H, W) without a singleton channel.
    depth = np.asarray(depth_image).squeeze()
    labels = np.asarray(label_image).squeeze()
    assert depth.shape == (H, W), f"depth shape {depth.shape} vs ({H},{W})"
    assert labels.shape == (H, W), f"labels shape {labels.shape} vs ({H},{W})"

    valid_mask = np.isfinite(depth)

    # Pixel grid (u, v) with 0-based pixel coordinates (center at (cx, cy) via K).
    u, v = np.meshgrid(
        np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)
    )
    homog = np.stack(
        (u, v, np.ones((H, W), dtype=np.float64)), axis=-1
    )  # (H,W,3)

    # Back-project: p_C = Z * K^{-1} [u v 1]^T.
    p_C = np.einsum("ij,hwj->hwi", K_inv, homog)  # (H,W,3)
    p_C *= depth[..., None]

    # Camera pose and rotations.
    R_WC = X_WC.rotation().matrix()  # (3,3)
    t_WC = X_WC.translation()  # (3,)
    R_CW = R_WC.T

    # World positions per pixel: p_W = R_WC p_C + t_WC.
    p_W = np.einsum("ij,hwj->hwi", R_WC, p_C) + t_WC

    # Per-pixel world-space velocity, initialized to zero.
    v_W = np.zeros_like(p_W)

    # Reserved labels as ints (match label_image values).
    reserved = {
        int(RenderLabel.kEmpty),
        int(RenderLabel.kDoNotRender),
        int(RenderLabel.kDontCare),
        int(RenderLabel.kUnspecified),
    }

    for lv in np.unique(labels):
        if int(lv) in reserved:
            continue
        body = label_to_body.get(int(lv))
        if body is None:
            continue

        mask = (labels == lv) & valid_mask
        if not np.any(mask):
            continue

        # Body pose and spatial velocity (world frame).
        X_WB = body.EvalPoseInWorld(plant_context)
        V_WB = body.EvalSpatialVelocityInWorld(plant_context)
        p_WB = X_WB.translation()
        w_WB = V_WB.rotational()  # (3,)
        v_WB = V_WB.translational()  # (3,)

        pts_W = p_W[mask]  # (N,3)
        rel_W = pts_W - p_WB  # (N,3)
        # v_W(point on rigid body) = v_WB + w_WB × rel_W
        vel_W = v_WB + np.cross(w_WB, rel_W)
        v_W[mask] = vel_W

    # Camera spatial velocity if available; else assume zero.
    if camera_body is not None:
        V_WC = camera_body.EvalSpatialVelocityInWorld(plant_context)
        w_WC = V_WC.rotational()
        v_WC = V_WC.translational()
    else:
        w_WC = np.zeros(3)
        v_WC = np.zeros(3)

    # Relative world velocity of points as seen by a moving, rotating camera:
    # v_rel_W = v_W - v_WC - w_WC × (p_W - p_WC), where p_WC = t_WC.
    rel_pos_W = p_W - t_WC  # (H,W,3)
    cross_term = np.cross(w_WC, rel_pos_W)  # (H,W,3) via numpy broadcasting
    v_rel_W = v_W - v_WC - cross_term

    # Express relative velocity in camera frame: v_C = R_CW * v_rel_W.
    v_C = np.einsum("ij,hwj->hwi", R_CW, v_rel_W)

    # Perspective projection time derivatives.
    Xc, Yc, Zc = p_C[..., 0], p_C[..., 1], p_C[..., 2]
    Xd, Yd, Zd = v_C[..., 0], v_C[..., 1], v_C[..., 2]

    Z_safe = np.where(Zc == 0.0, 1e-9, Zc)
    u_dot = fx * (Xd * Z_safe - Xc * Zd) / (Z_safe**2)
    v_dot = fy * (Yd * Z_safe - Yc * Zd) / (Z_safe**2)

    # Zero flow where depth is invalid.
    u_dot = np.where(valid_mask, u_dot, 0.0)
    v_dot = np.where(valid_mask, v_dot, 0.0)

    flow = np.stack((u_dot, v_dot), axis=-1).astype(np.float32)
    return flow


# def calculate_average_optical_flow(
#     *,
#     plant: MultibodyPlant,
#     plant_context_t0: Context,
#     plant_context_t1: Context,
#     scene_graph,
#     camera_info: CameraInfo,
#     X_WC_t0: RigidTransform,
#     X_WC_t1: RigidTransform,
#     depth_image: np.ndarray,
#     label_image: np.ndarray,
#     dt: float,
# ) -> np.ndarray:
#     """
#     Compute average optical flow (Δu/Δt, Δv/Δt) between two simulation states.

#     Args:
#     ----
#         plant: MultibodyPlant containing the world.
#         plant_context_t0: Context at time t₀.
#         plant_context_t1: Context at time t₁.
#         scene_graph: SceneGraph for geometry introspection.
#         camera_info: Camera intrinsics.
#         X_WC_t0: Camera pose in world at time t₀.
#         X_WC_t1: Camera pose in world at time t₁.
#         depth_image: (H,W) depth map at t₀.
#         label_image: (H,W) RenderLabel image at t₀.
#         dt: Finite time interval between the two contexts.

#     Returns:
#     -------
#         flow: (H,W,2) array giving average flow in px/s.

#     """
#     assert dt > 0, "Δt must be positive"

#     # --- Intrinsics ---
#     H, W = camera_info.height(), camera_info.width()
#     K = camera_info.intrinsic_matrix()
#     K_inv = np.linalg.inv(K)
#     fx, fy = K[0, 0], K[1, 1]
#     cx, cy = K[0, 2], K[1, 2]

#     depth = np.asarray(depth_image).squeeze()
#     labels = np.asarray(label_image).squeeze()
#     assert depth.shape == (H, W)
#     assert labels.shape == (H, W)
#     valid = np.isfinite(depth)

#     # --- Build pixel grid and back-project to 3D in camera C₀ ---
#     u, v = np.meshgrid(np.arange(W), np.arange(H))
#     homog = np.stack((u, v, np.ones_like(u)), axis=-1)
#     p_C0 = np.einsum("ij,hwj->hwi", K_inv, homog) * depth[..., None]  # (H,W,3)

#     # --- Transform to world at t₀ ---
#     R_WC0 = X_WC_t0.rotation().matrix()
#     t_WC0 = X_WC_t0.translation()
#     p_W0 = np.einsum("ij,hwj->hwi", R_WC0, p_C0) + t_WC0  # (H,W,3)

#     # --- Map each label to its body ---
#     inspector: SceneGraphInspector = scene_graph.model_inspector()
#     label_to_body = {}
#     for gid in inspector.GetAllGeometryIds(Role.kPerception):
#         props = inspector.GetPerceptionProperties(gid)
#         if props is None or not props.HasProperty("label", "id"):
#             continue
#         lbl = int(props.GetProperty("label", "id"))
#         frame_id = inspector.GetFrameId(gid)
#         if frame_id == inspector.world_frame_id():
#             continue
#         label_to_body[lbl] = plant.GetBodyFromFrameId(frame_id)

#     reserved = {
#         int(RenderLabel.kEmpty),
#         int(RenderLabel.kDoNotRender),
#         int(RenderLabel.kDontCare),
#         int(RenderLabel.kUnspecified),
#     }
#     # --- Compute world positions at t₁ for all pixels (body-fixed lift) ---
#     p_W1 = np.zeros_like(p_W0)
#     for lv in np.unique(labels):
#         if int(lv) in reserved:
#             continue
#         body = label_to_body.get(int(lv))
#         if body is None:
#             continue

#         mask = (labels == lv) & valid
#         if not np.any(mask):
#             continue

#         # Poses at t0 and t1
#         X_WB0 = body.EvalPoseInWorld(plant_context_t0)
#         X_WB1 = body.EvalPoseInWorld(plant_context_t1)
#         R_WB0, t_WB0 = X_WB0.rotation().matrix(), X_WB0.translation()
#         R_WB1, t_WB1 = X_WB1.rotation().matrix(), X_WB1.translation()

#         # Points at t0 in body coords (body-fixed coordinates are constant)
#         # p_B = R_WB0^T (p_W0 - t_WB0)    -> shapes: (3,3) @ (N,3) -> (N,3)
#         p_B = np.einsum("ij,nj->ni", R_WB0.T, p_W0[mask] - t_WB0)

#         # Carry body-fixed points to world at t1
#         # p_W1 = R_WB1 p_B + t_WB1
#         p_W1_mask = np.einsum("ij,nj->ni", R_WB1, p_B) + t_WB1
#         p_W1[mask] = p_W1_mask

#     # # --- Compute world positions at t₁ for all pixels ---
#     # p_W1 = np.zeros_like(p_W0)
#     # for lv in np.unique(labels):
#     #     if int(lv) in reserved:
#     #         continue
#     #     body = label_to_body.get(int(lv))
#     #     if body is None:
#     #         continue
#     #     mask = (labels == lv) & valid
#     #     if not np.any(mask):
#     #         continue
#     #     X_WB0 = body.EvalPoseInWorld(plant_context_t0)
#     #     X_WB1 = body.EvalPoseInWorld(plant_context_t1)
#     #     T_B0B1 = X_WB1.multiply(X_WB0.inverse())  # body motion between t₀,t₁

#     #     rel_B0 = np.einsum(
#     #         "ij,nj->ni",
#     #         X_WB0.rotation().inverse().matrix(),
#     #         p_W0[mask] - X_WB0.translation(),
#     #     )
#     #     # rel_B0 = np.einsum(
#     #     #     "ij,hwj->hwi",
#     #     #     X_WB0.rotation().inverse().matrix(),
#     #     #     p_W0[mask] - X_WB0.translation(),
#     #     # )
#     #     p_W1_body = (
#     #         np.einsum("ij,nj->ni", T_B0B1.rotation().matrix(), rel_B0)
#     #         + T_B0B1.translation()
#     #     )
#     #     p_W1[mask] = (
#     #         np.einsum("ij,nj->ni", X_WB0.rotation().matrix(), p_W1_body)
#     #         + X_WB0.translation()
#     #     )

#     # --- Project both to camera frames ---
#     R_C0W = R_WC0.T
#     R_WC1 = X_WC_t1.rotation().matrix()
#     t_WC1 = X_WC_t1.translation()
#     R_C1W = R_WC1.T

#     p_C1 = np.einsum("ij,hwj->hwi", R_C1W, p_W1 - t_WC1)
#     p_C0 = np.einsum("ij,hwj->hwi", R_C0W, p_W0 - t_WC0)

#     # --- Project to pixels ---
#     def project(pC):
#         X, Y, Z = pC[..., 0], pC[..., 1], np.clip(pC[..., 2], 1e-9, None)
#         u = fx * X / Z + cx
#         v = fy * Y / Z + cy
#         return np.stack([u, v], axis=-1)

#     uv0 = project(p_C0)
#     uv1 = project(p_C1)

#     # --- Compute average flow in px/s ---
#     flow = (uv1 - uv0) / dt
#     flow[~valid] = 0

#     return flow.astype(np.float32)


def calculate_average_optical_flow(
    *,
    plant: MultibodyPlant,
    plant_context_t0: Context,
    plant_context_t1: Context,
    scene_graph,
    camera_info: CameraInfo,
    X_WC_t0: RigidTransform,
    X_WC_t1: RigidTransform,
    depth_image: np.ndarray,
    label_image: np.ndarray,
    dt: float,
    max_magnitude: float = float("inf"),  # px/s cap to suppress spikes
) -> np.ndarray:
    """
    Compute average optical flow (Δu/Δt, Δv/Δt) between two simulation states.

    Args:
    ----
        ...

    Returns:
    -------
        flow: (H,W,2) array giving average flow in px/s.

    """
    assert dt > 0, "Δt must be positive"

    # --- Camera intrinsics ---
    H, W = camera_info.height(), camera_info.width()
    K = camera_info.intrinsic_matrix()
    K_inv = np.linalg.inv(K)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # print(f"Camera intrinsics: fx={fx}, fy={fy}, cx={K[0,2]}, cy={K[1,2]}")

    depth = np.asarray(depth_image).squeeze()
    labels = np.asarray(label_image).squeeze()
    assert depth.shape == (H, W)
    assert labels.shape == (H, W)
    valid = np.isfinite(depth)

    # --- Back-project points at t₀ ---
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    homog = np.stack((u, v, np.ones_like(u)), axis=-1)
    p_C0 = np.einsum("ij,hwj->hwi", K_inv, homog) * depth[..., None]

    # --- Transform to world ---
    R_WC0 = X_WC_t0.rotation().matrix()
    t_WC0 = X_WC_t0.translation()
    p_W0 = np.einsum("ij,hwj->hwi", R_WC0, p_C0) + t_WC0

    # --- Label → body mapping ---
    inspector: SceneGraphInspector = scene_graph.model_inspector()
    label_to_body = {}
    for gid in inspector.GetAllGeometryIds(Role.kPerception):
        props = inspector.GetPerceptionProperties(gid)
        if props is None or not props.HasProperty("label", "id"):
            continue
        lbl = int(props.GetProperty("label", "id"))
        frame_id = inspector.GetFrameId(gid)
        if frame_id == inspector.world_frame_id():
            continue
        label_to_body[lbl] = plant.GetBodyFromFrameId(frame_id)

    reserved = {
        int(RenderLabel.kEmpty),
        int(RenderLabel.kDoNotRender),
        int(RenderLabel.kDontCare),
        int(RenderLabel.kUnspecified),
    }

    # --- Compute positions at t₁ ---
    p_W1 = np.zeros_like(p_W0)
    for lv in np.unique(labels):
        if int(lv) in reserved:
            continue
        body = label_to_body.get(int(lv))
        if body is None:
            continue
        mask = (labels == lv) & valid
        if not np.any(mask):
            continue

        X_WB0 = body.EvalPoseInWorld(plant_context_t0)
        X_WB1 = body.EvalPoseInWorld(plant_context_t1)
        R_WB0, t_WB0 = X_WB0.rotation().matrix(), X_WB0.translation()
        R_WB1, t_WB1 = X_WB1.rotation().matrix(), X_WB1.translation()
        p_B = np.einsum("ij,nj->ni", R_WB0.T, p_W0[mask] - t_WB0)
        p_W1[mask] = np.einsum("ij,nj->ni", R_WB1, p_B) + t_WB1

    # --- Project to pixels ---
    def project(pC):
        X, Y, Z = pC[..., 0], pC[..., 1], np.clip(pC[..., 2], 1e-9, None)
        u = fx * X / Z + cx
        v = fy * Y / Z + cy
        return np.stack([u, v], axis=-1)

    R_C0W = R_WC0.T
    R_WC1 = X_WC_t1.rotation().matrix()
    t_WC1 = X_WC_t1.translation()
    R_C1W = R_WC1.T
    p_C0 = np.einsum("ij,hwj->hwi", R_C0W, p_W0 - t_WC0)
    p_C1 = np.einsum("ij,hwj->hwi", R_C1W, p_W1 - t_WC1)

    uv0 = project(p_C0)
    uv1 = project(p_C1)
    flow = (uv1 - uv0) / dt
    flow[~valid] = 0

    # --- Clip flow magnitudes without changing direction ---
    mag = np.linalg.norm(flow, axis=-1, keepdims=True)  # (H,W,1)
    scale = np.minimum(1.0, max_magnitude / (mag + 1e-9))  # (H,W,1)
    flow = flow * scale  # broadcast-safe rescaling

    return flow.astype(np.float32)
