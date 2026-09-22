# Adapted from the Pi3-licensed source snapshot for the ZIL
# research candidate. See license/THIRD_PARTY_NOTICES.md#pi3-source-license.
"""
Data adapter — converts BenchmarkKITTIDataset sample to ZIL input format.

ZIL uses the project's own data format, so this adapter restructures
the flat benchmark sample into the format ZIL.forward() expects.

Key designs:
- ZIL expects imgs in [B, N, 3, H, W] format, values [0, 1]
- Point cloud stays in **LiDAR frame** (NOT camera frame), matching training
- Image normalization mirrors BaseDataset with intrinsic_normalize:
    - if intrinsic_normalize=True: FoV-based center-crop + Lanczos rescale to
      (img_W, img_H) with target_fov_x_deg.
    - The crop center is selected automatically from camera intrinsics. When an
      off-center principal point calls for an image-centered crop, the adapter derives a
      GT-free optical-axis rotation from K and the actual crop window.  The ZIL
      wrapper right-multiplies its inverse into the decoded cam2ref rotation.
    - else: direct resize to (img_W, img_H).
- Normalization follows the same pipeline as BaseDataset._normalize_for_zil:
    1. points beyond pc_truncate_radius_m are dropped (physical meters)
    2. lidar_pcd is divided by utonia_input_scale (default 5.0)
    3. serialization depth > 16 is rejected (skip sample)
    4. point_scale normalizes point/depth outputs (default 75.0)
    5. translation_scale normalizes pose translation (default 10.0)
- GT pose is cam2ref (camera -> reference):
    same:  cam2ref = inv(lidar2cam_static)
           (P_random is NOT used — ZIL sees unperturbed data unlike other I2P methods)
    cross: cam2ref = inv(lidar2cam_cross)
"""

import math

import numpy as np
import torch
import cv2


DEFAULT_CFG = {
    'patch_size': 14,
    'grid_size': 0.01,
    'axis_align': True,
    'point_scale': 75.0,
    'pc_truncate_radius_m': 75.0,
    'translation_scale': 10.0,
    'utonia_input_scale': 5.0,
    'intrinsic_normalize_pp_offset_thresh': 0.1,
}


def _camera_matrix_scaling(K, s):
    K_new = K.copy()
    K_new[0, :] *= s
    K_new[1, :] *= s
    return K_new


def _camera_matrix_cropping(K, dx, dy):
    K_new = K.copy()
    K_new[0, 2] -= dx
    K_new[1, 2] -= dy
    return K_new


def _minimal_rotation(source, target):
    """Return the minimum-angle rotation that maps source onto target.

    Both vectors are expressed in the same right-handed frame.  This is a
    dependency-free Rodrigues implementation of the one-vector alignment used
    by ``scipy.spatial.transform.Rotation.align_vectors``.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source /= np.linalg.norm(source)
    target /= np.linalg.norm(target)

    cross = np.cross(source, target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    sine = float(np.linalg.norm(cross))
    if sine < 1e-12:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)

        # Opposite vectors: choose a stable axis perpendicular to source.
        basis = np.eye(3, dtype=np.float64)[np.argmin(np.abs(source))]
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)

    skew = np.array([
        [0.0,      -cross[2],  cross[1]],
        [cross[2],  0.0,      -cross[0]],
        [-cross[1], cross[0],  0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + skew + (
        skew @ skew
    ) * ((1.0 - cosine) / (sine * sine))


def _image_center_pose_compensation(K, crop_bbox):
    """Derive a GT-free rotation compensation for an off-axis center crop.

    The center of an image-centered crop generally does not coincide with the
    physical camera's principal point.  Treating that center ray as the optical
    axis defines a virtual camera V with the same origin as the physical camera
    C.  ``R_cam_from_virtual`` maps V coordinates into C coordinates.  A network
    prediction interpreted as ``T_ref_from_virtual`` is converted back to
    ``T_ref_from_cam`` by right-multiplying ``R_cam_from_virtual.T``.

    Args:
        K: physical camera intrinsics in the same pixel coordinates as bbox.
        crop_bbox: exclusive (left, top, right, bottom) crop in those pixels.

    Returns:
        right_rotation: 3x3 rotation to right-multiply into cam2ref.
        center_ray: unit crop-center ray expressed in the physical camera frame.
    """
    left, top, right, bottom = [float(x) for x in crop_bbox]
    crop_center = np.array([
        0.5 * (left + right),
        0.5 * (top + bottom),
        1.0,
    ], dtype=np.float64)
    center_ray = np.linalg.solve(np.asarray(K, dtype=np.float64), crop_center)
    ray_norm = float(np.linalg.norm(center_ray))
    if not np.isfinite(ray_norm) or ray_norm < 1e-12:
        raise ValueError(
            f'[ZIL-Benchmark] Invalid crop-center ray for K={K}, bbox={crop_bbox}'
        )
    center_ray /= ray_norm

    optical_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_cam_from_virtual = _minimal_rotation(optical_axis, center_ray)
    return R_cam_from_virtual.T, center_ray


def _intrinsic_normalize_image(
    img_hwc,
    K,
    W_t,
    H_t,
    target_fov_x_deg,
    pp_offset_thresh=0.1,
):
    """Automatically select the crop center, then apply a FoV crop and resize.

    Returns:
        img_out: (H_t, W_t, 3) float32
        K_out:   (3, 3) float64 with exact target focal length
        meta:    crop diagnostics and an optional 3x3 right-rotation
                 compensation derived without GT
    """
    alpha_x_t = math.radians(target_fov_x_deg)
    fx_t = W_t / (2.0 * math.tan(alpha_x_t / 2.0))
    fy_t = fx_t
    alpha_y_t = 2.0 * math.atan(H_t / (2.0 * fy_t))

    H, W = img_hwc.shape[:2]
    cx_f, cy_f = float(K[0, 2]), float(K[1, 2])
    pp_offset_x = abs(cx_f - W / 2.0) / max(float(W), 1.0)
    pp_offset_y = abs(cy_f - H / 2.0) / max(float(H), 1.0)
    center_on_image = pp_offset_x > pp_offset_thresh or pp_offset_y > pp_offset_thresh

    if not center_on_image:
        cx, cy = np.round(K[:2, 2]).astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        if min_margin_x <= W / 5 or min_margin_y <= H / 5:
            raise ValueError(
                f'[ZIL-Benchmark] Bad principal point for intrinsic normalization: '
                f'W={W}, H={H}, cx={cx}, cy={cy}'
            )

        l0 = cx - min_margin_x
        t0 = cy - min_margin_y
        r0 = cx + min_margin_x
        b0 = cy + min_margin_y
        img_hwc = img_hwc[t0:b0, l0:r0, :]
        K = _camera_matrix_cropping(K, dx=l0, dy=t0)
        H, W = img_hwc.shape[:2]

    fx = float(K[0, 0])
    fy = float(K[1, 1])

    # Crop window in native pixels
    w_crop_f = 2.0 * fx * math.tan(alpha_x_t / 2.0)
    h_crop_f = 2.0 * fy * math.tan(alpha_y_t / 2.0)
    w_crop_i = max(1, min(W, int(round(w_crop_f))))
    h_crop_i = max(1, min(H, int(round(h_crop_f))))

    # Center-crop
    l = max(0, (W - w_crop_i) // 2)
    t = max(0, (H - h_crop_i) // 2)
    r = l + w_crop_i
    b = t + h_crop_i
    img_crop = img_hwc[t:b, l:r, :]

    right_rotation_compensation = None
    center_ray = None
    # An off-axis image-centered crop defines a virtual optical axis; compensate
    # it using only the camera intrinsics and the crop window.
    if center_on_image:
        right_rotation_compensation, center_ray = _image_center_pose_compensation(
            K,
            (l, t, r, b),
        )

    K_crop = K.copy()
    K_crop[0, 2] -= l
    K_crop[1, 2] -= t

    # Resize to target
    img_out = cv2.resize(img_crop, (W_t, H_t), interpolation=cv2.INTER_LANCZOS4)

    # Snap to analytical target intrinsics
    K_out = np.array([
        [fx_t,   0.0,  W_t / 2.0],
        [0.0,   fy_t,  H_t / 2.0],
        [0.0,    0.0,        1.0],
    ], dtype=np.float64)
    meta = {
        'principal_point_offset_fraction': (pp_offset_x, pp_offset_y),
        'crop_bbox': (l, t, r, b),
        'crop_center_ray': center_ray,
        'pose_right_rotation_compensation': right_rotation_compensation,
    }
    return img_out, K_out, meta


def _align_lidar_frame(pc_raw, lidar2cam, dataset_name):
    """Apply the same LiDAR axis alignment used by BaseDataset.__getitem__.

    The benchmark sample only carries lidar2cam, not lidar2world.  If
    p_new = R @ p_old, then the equivalent camera transform is
    lidar2cam_new = lidar2cam_old @ R.T.
    """
    from .data.lidar_axis_align import get_alignment_matrix

    R = get_alignment_matrix(dataset_name)
    if np.allclose(R, np.eye(3), atol=1e-9):
        return pc_raw, lidar2cam

    pc_aligned = (pc_raw.astype(np.float64) @ R.T).astype(np.float32)
    R_inv_4x4 = np.eye(4, dtype=np.float64)
    R_inv_4x4[:3, :3] = R.T
    lidar2cam_aligned = lidar2cam.astype(np.float64) @ R_inv_4x4
    return pc_aligned, lidar2cam_aligned


def _check_serialization_depth(pc_coords, grid_size):
    """Return serialization depth bits for Utonia coordinate quantization."""
    if len(pc_coords) == 0:
        return 1
    pc_extent = float((pc_coords.max(axis=0) - pc_coords.min(axis=0)).max())
    if pc_extent < 1e-8:
        return 1
    depth_bits = max(1, int(np.ceil(np.log2(pc_extent / grid_size + 1))))
    return depth_bits


def adapt_batch(sample, cfg: dict = None) -> dict:
    """
    Convert BenchmarkKITTIDataset sample to ZIL input format.

        The normalization exactly mirrors BaseDataset._normalize_for_zil:
            1. Point cloud in LiDAR frame is divided by utonia_input_scale.
            2. Serialization depth > 16 raises ValueError to skip this sample.
            3. point_scale and translation_scale are fixed constants from config.

        GT pose convention:
            - same mode:  cam2ref = inv(lidar2cam_static)
                    ZIL sees the original unperturbed data, so the GT is simply
                    the true static camera-to-lidar calibration.
                    (P_random is NOT used — other I2P methods apply P_random to the
                     camera-frame PC, but ZIL takes PC in lidar frame directly.)
            - cross mode: cam2ref = inv(lidar2cam_cross)

    Both are expressed as 4×4 in **physical** (unnormalized) meters.
    ZIL predicts normalized translation, and benchmark recovery uses
    translation_scale from this adapter.

    Args:
        sample: dict from BenchmarkKITTIDataset
        cfg:    optional config overrides

    Returns:
        dict with:
            - imgs:        [1, 1, 3, H, W]  float32 [0, 1]
            - pc_coords:   list of [N, 3]   float32 (lidar frame / utonia_input_scale)
            - point_scale: float             constant point/depth normalization factor
            - translation_scale: float       constant translation normalization factor
            - utonia_input_scale: float      lidar preprocessing scale for Utonia input
            - cam2ref:     [4, 4] float64    GT cam->reference in physical meters
            - pose_right_rotation_compensation: optional [3, 3] float64,
              derived for an off-axis image-centered crop
    """
    c = {**DEFAULT_CFG, **(cfg or {})}
    img_H = c['img_H']
    img_W = c['img_W']
    grid_size = float(c['grid_size'])
    point_scale = float(c['point_scale'])
    translation_scale = float(c['translation_scale'])
    utonia_input_scale = float(c['utonia_input_scale'])

    pc_truncate_radius_m = float(c.get('pc_truncate_radius_m', 0.0))
    axis_align = bool(c.get('axis_align', True))
    intrinsic_normalize = bool(c.get('intrinsic_normalize', False))
    target_fov_x_deg = float(c.get('target_fov_x_deg', 45.5))
    pp_offset_thresh = float(c.get('intrinsic_normalize_pp_offset_thresh', 0.1))

    frame_mode = sample.get('frame_mode', 'same')

    # ==================================================================
    # 1. Point cloud: keep in LiDAR frame, apply Utonia input scaling
    # ==================================================================
    pc_raw = sample['pc'].astype(np.float64)  # (N, 3) velodyne/LiDAR frame
    if pc_raw.ndim == 2 and pc_raw.shape[0] == 3:
        pc_raw = pc_raw.T

    lidar2cam_phys = sample['lidar2cam'].astype(np.float64)  # [4, 4]
    if axis_align and not bool(sample.get('axis_aligned', False)):
        pc_raw, lidar2cam_phys = _align_lidar_frame(
            pc_raw,
            lidar2cam_phys,
            sample.get('dataset', ''),
        )

    # Radial truncation: drop points beyond pc_truncate_radius_m (physical meters)
    if pc_truncate_radius_m > 0:
        radii = np.linalg.norm(pc_raw, axis=1)
        keep_mask = radii <= pc_truncate_radius_m
        if keep_mask.any():
            pc_raw = pc_raw[keep_mask]

    pc_scaled = pc_raw / utonia_input_scale

    # Serialization depth check: skip sample if depth > 16.
    depth_bits = _check_serialization_depth(pc_scaled, grid_size)
    if depth_bits > 16:
        scene = sample.get('scene', 'unknown')
        idx = sample.get('idx', 'unknown')
        raise ValueError(
            f'[ZIL-Benchmark] Serialization depth {depth_bits} > 16 '
            f'for {scene}/{idx}. Skipping sample.'
        )

    # ==================================================================
    # 2. Image: load → [crop top] → [intrinsic_normalize or resize], [0, 1]
    # ==================================================================
    if 'image' in sample:
        img_hwc = np.asarray(sample['image'])
        if img_hwc.ndim != 3 or img_hwc.shape[2] != 3:
            raise ValueError('sample image must be an RGB HxWx3 array')
        img_hwc = img_hwc.astype(np.float32)
        if img_hwc.size and float(img_hwc.max()) > 1.0:
            img_hwc /= 255.0
    else:
        img_bgr = cv2.imread(sample['img_path'])
        if img_bgr is None:
            raise ValueError(f"Could not read image: {sample['img_path']}")
        img_hwc = img_bgr[..., ::-1].copy().astype(np.float32) / 255.0  # RGB [0,1]
    K = sample['K'].copy().astype(np.float64)

    crop_top = c.get('crop_original_top_rows', 0)
    if crop_top > 0 and img_hwc.shape[0] > crop_top:
        img_hwc = img_hwc[crop_top:, :, :]
        K = _camera_matrix_cropping(K, dx=0, dy=crop_top)

    intrinsic_normalize_meta = None
    if intrinsic_normalize:
        # FoV-based crop + Lanczos resize; the crop center is selected from K.
        img_hwc, K, intrinsic_normalize_meta = _intrinsic_normalize_image(
            img_hwc,
            K,
            img_W,
            img_H,
            target_fov_x_deg,
            pp_offset_thresh=pp_offset_thresh,
        )
    else:
        img_scale = c.get('img_scale', None)
        if img_scale is not None:
            orig_h, orig_w = img_hwc.shape[0], img_hwc.shape[1]
            new_w = int(round(orig_w * img_scale))
            new_h = int(round(orig_h * img_scale))
            img_hwc = cv2.resize(img_hwc, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            K = _camera_matrix_scaling(K, img_scale)

            cur_h, cur_w = img_hwc.shape[0], img_hwc.shape[1]
            dx = max(int((cur_w - img_W) / 2), 0)
            dy = max(int((cur_h - img_H) / 2), 0)
            img_hwc = img_hwc[dy:dy + img_H, dx:dx + img_W, :]
            K = _camera_matrix_cropping(K, dx=dx, dy=dy)

            if img_hwc.shape[0] < img_H or img_hwc.shape[1] < img_W:
                pad_h = img_H - img_hwc.shape[0]
                pad_w = img_W - img_hwc.shape[1]
                img_hwc = np.pad(img_hwc, ((0, pad_h), (0, pad_w), (0, 0)))
        else:
            # fallback: direct resize to (img_W, img_H) — KITTI default
            orig_H, orig_W = img_hwc.shape[:2]
            img_hwc = cv2.resize(img_hwc, (img_W, img_H), interpolation=cv2.INTER_LINEAR)
            K = _camera_matrix_scaling(K, 1.0)  # copy already done
            K[0, :] *= img_W / orig_W
            K[1, :] *= img_H / orig_H

    img_tensor = torch.from_numpy(
        img_hwc.transpose(2, 0, 1)  # [3, H, W]
    ).float()
    imgs = img_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]

    # ==================================================================
    # 3. Intrinsics already updated above together with image transform
    # ==================================================================

    # ==================================================================
    # 4. Compute GT cam2ref
    # ==================================================================
    if frame_mode == 'same':
        # same mode: PC and image from same frame.
        # ZIL sees original unperturbed data (PC in lidar frame + original image).
        # P_random is NOT applied to ZIL's input (unlike other I2P methods which
        # apply P_random to the camera-frame PC). Therefore the GT is simply the
        # true camera-to-lidar rigid transform — without P_random.
        cam2ref_phys = np.linalg.inv(lidar2cam_phys)
    else:
        # cross mode: lidar2cam is already velo_i → cam_j
        cam2ref_phys = np.linalg.inv(lidar2cam_phys)

    # ==================================================================
    # 5. GT cam2ref in physical meters for benchmark comparison
    # ==================================================================

    return {
        'imgs': imgs,                                        # [1, 1, 3, H, W]
        'pc_coords': [pc_scaled.astype(np.float32)],         # list of [N, 3], lidar frame / utonia_input_scale
        'point_scale': point_scale,
        'translation_scale': translation_scale,
        'utonia_input_scale': utonia_input_scale,
        'cam2ref': cam2ref_phys.astype(np.float64),          # [4, 4] GT cam->reference (physical meters)
        'camera_intrinsics': K.astype(np.float64),           # [3, 3]
        # Optional, GT-free correction for an off-axis image-centered crop.
        # NetworkWrapper right-multiplies it into
        # the decoded cam2ref rotation; translation is intentionally unchanged.
        'pose_right_rotation_compensation': (
            intrinsic_normalize_meta.get('pose_right_rotation_compensation')
            if intrinsic_normalize_meta is not None else None
        ),
        'intrinsic_normalize_diag': intrinsic_normalize_meta,
    }
