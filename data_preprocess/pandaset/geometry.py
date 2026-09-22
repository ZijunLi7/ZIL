"""PandaSet geometry and filtering used by the ZIL prepared-data contract."""
from typing import List, Tuple
import numpy as np
from PIL import Image
import transforms3d as t3d


DEFAULT_TEST_SEQUENCES = [
    "011",
    "122",
    "124",
    "030",
    "109",
    "043",
    "084",
    "115",
    "090",
]

PANDASET_MAIN_PANDAR64_TO_FLU = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

PANDASET_POSE_FROM_MAIN_PANDAR64 = np.array(
    [
        [-0.998884627839, -0.010052580399, -0.046135083114, -0.002621766283],
        [0.010803606755, -0.999812686110, -0.016058479836, 0.815675193816],
        [-0.045965012212, -0.016538993951, 0.998806126999, 1.858660557447],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

def pose_to_matrix(pose: dict) -> np.ndarray:
    heading = pose["heading"]
    position = pose["position"]
    quat = np.array(
        [heading["w"], heading["x"], heading["y"], heading["z"]],
        dtype=np.float64,
    )
    trans = np.array(
        [position["x"], position["y"], position["z"]],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = t3d.quaternions.quat2mat(quat)
    T[:3, 3] = trans
    return T

def camera_intrinsics_to_matrix(intrinsics, img_scale: float) -> np.ndarray:
    K = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    K[0, :] *= float(img_scale)
    K[1, :] *= float(img_scale)
    K[2, 2] = 1.0
    return K

def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate(
        [pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)],
        axis=1,
    )
    return (pts_h @ T.T)[:, :3]

def estimate_surface_normals(
    points: np.ndarray,
    radius: float = 0.6,
    max_nn: int = 30,
) -> np.ndarray:
    """Estimate unit normals in local main_pandar64 coordinates (+Z up)."""
    try:
        import open3d
    except ImportError as exc:
        raise ImportError(
            "PandaSet preprocessing requires open3d to save intensity_normals"
        ) from exc

    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError(f"Expected points with shape (N, 3+), got {xyz.shape}")
    if xyz.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    cloud = open3d.geometry.PointCloud()
    cloud.points = open3d.utility.Vector3dVector(xyz[:, :3])
    cloud.estimate_normals(
        search_param=open3d.geometry.KDTreeSearchParamHybrid(
            radius=float(radius),
            max_nn=int(max_nn),
        )
    )
    # The saved main_pandar64 static-calibration frame has physical up at +Z.
    cloud.orient_normals_to_align_with_direction([0.0, 0.0, 1.0])
    normals = np.asarray(cloud.normals, dtype=np.float32)
    if normals.shape != (len(xyz), 3) or not np.isfinite(normals).all():
        raise ValueError(f"Invalid estimated normals shape/content: {normals.shape}")
    return normals

def find_nearest_timestamp(timestamps: List[float], timestamp: float) -> Tuple[int, float]:
    ts = np.asarray(timestamps, dtype=np.float64)
    idx = int(np.argmin(np.abs(ts - float(timestamp))))
    return idx, float(abs(ts[idx] - float(timestamp)))

def make_depth_map(
    pc_lidar: np.ndarray,
    lidar2cam: np.ndarray,
    K: np.ndarray,
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, int]:
    width, height = image_size
    pc_cam = transform_points(lidar2cam, pc_lidar.astype(np.float64))

    depth = pc_cam[:, 2]
    uvz = pc_cam @ K.T
    valid = (
        np.isfinite(uvz).all(axis=1)
        & np.isfinite(depth)
        & (depth > 0.0)
        & (np.abs(uvz[:, 2]) > 1e-8)
    )
    if not np.any(valid):
        return np.zeros((height, width), dtype=np.float32), 0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uv = uvz[valid, :2] / uvz[valid, 2:3]
    depth_valid = depth[valid]
    finite_uv = np.isfinite(uv).all(axis=1)
    uv = uv[finite_uv]
    depth_valid = depth_valid[finite_uv]

    inside = (
        (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(height))
    )
    uv = uv[inside]
    depth_valid = depth_valid[inside]

    depth_map = np.zeros((height, width), dtype=np.float32)
    if depth_valid.size == 0:
        return depth_map, 0

    u = uv[:, 0].astype(np.int32)
    v = uv[:, 1].astype(np.int32)

    # Far points first, nearer points overwrite when multiple points hit a pixel.
    sort_idx = np.argsort(depth_valid)[::-1]
    depth_map[v[sort_idx], u[sort_idx]] = depth_valid[sort_idx].astype(np.float32)
    return depth_map, int(depth_valid.size)

def resize_image(image: Image.Image, img_scale: float) -> Image.Image:
    if img_scale == 1.0:
        return image.copy()
    width, height = image.size
    out_size = (
        int(round(width * float(img_scale))),
        int(round(height * float(img_scale))),
    )
    return image.resize(out_size, resample=Image.BILINEAR)

def ego_vehicle_mask_flu(
    pc_lidar_frame: np.ndarray,
    x_min: float = -2.0,
    x_max: float = 3.0,
    y_min: float = -2.0,
    y_max: float = 2.0,
    z_min: float = -1.0,
    z_max: float = 1.0,
) -> np.ndarray:
    """Return mask for PandaSet ego/hood points inside a FLU box.

    Saved PandaSet points are in the official main_pandar64 static-calibration
    frame (+X left, +Y back, +Z up). The loader applies main_pandar64->FLU alignment. The exclusion box
    is defined in that aligned frame.
    """
    pc_flu = pc_lidar_frame.astype(np.float64) @ PANDASET_MAIN_PANDAR64_TO_FLU.T
    return (
        (pc_flu[:, 0] >= float(x_min))
        & (pc_flu[:, 0] <= float(x_max))
        & (pc_flu[:, 1] >= float(y_min))
        & (pc_flu[:, 1] <= float(y_max))
        & (pc_flu[:, 2] >= float(z_min))
        & (pc_flu[:, 2] <= float(z_max))
    )
