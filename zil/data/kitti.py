"""
Flat per-frame KITTI dataset for I2P benchmark evaluation.

Supports two frame modes controlled by ``frame_mode``:

* **same** — point cloud and image come from the **same frame**.
  A random rigid perturbation ``P_random`` is generated; the sample includes
  both ``P_random`` and ``gt_pose = inv(P_random)`` so that every
  method's ``adapt_batch`` uses the same GT without regenerating it.

* **cross** — point cloud from frame *i* paired with an image from a
  **different frame** *j* (searched within ``±max_frame_gap`` frames and
  ``max_dist`` metres).  ``lidar2cam`` encodes the full transform from
  frame *i*'s velodyne to frame *j*'s camera, and the GT relative pose
  is the camera-to-camera transform ``cam_i_to_cam_j``.

Data layout expected (from preprocess_kitti.py):
    data_root/
        calib/{seq}/calib.txt
        poses/{seq}/{frame}.npy       — 4×4 cam0-to-world pose
        sequences/{seq}_{chunk}/
            lidar/{frame}.npy          — (N, 3) [x,y,z]
            intensity_normals/{frame}.npy   — (N, 4) [intensity,nx,ny,nz]
            image_2/{frame}.png
            image_3/{frame}.png
"""

import math
import os
import random

import numpy as np
from torch.utils.data import Dataset

from .calibration import KittiCalibHelper


# ──────────────────────────────────────────────────────────────
#  Random transform utilities (shared by all I2P methods)
# ──────────────────────────────────────────────────────────────

# Default perturbation hyper-parameters (matches CoFiI2P / CorrI2P / VP2P)
DEFAULT_RANDOM_TRANSFORM_CFG = {
    'P_tx_amplitude': 10.0,
    'P_ty_amplitude': 0.0,
    'P_tz_amplitude': 10.0,
    'P_Rx_amplitude': 0.0,
    'P_Ry_amplitude': 2.0 * math.pi,
    'P_Rz_amplitude': 0.0,
}


def _angles2rotation_matrix(angles):
    """[Rx, Ry, Rz] → 3×3 rotation (Rz @ Ry @ Rx)."""
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(angles[0]), -math.sin(angles[0])],
                   [0, math.sin(angles[0]),  math.cos(angles[0])]])
    Ry = np.array([[ math.cos(angles[1]), 0, math.sin(angles[1])],
                   [0, 1, 0],
                   [-math.sin(angles[1]), 0, math.cos(angles[1])]])
    Rz = np.array([[math.cos(angles[2]), -math.sin(angles[2]), 0],
                   [math.sin(angles[2]),  math.cos(angles[2]), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def generate_random_transform(cfg=None):
    """Generate a random 4×4 rigid transform for I2P benchmark.

    Returns:
        P_random: 4×4 float64 perturbation matrix
        P_inv:    4×4 float64 = inv(P_random)
    """
    c = {**DEFAULT_RANDOM_TRANSFORM_CFG, **(cfg or {})}
    t = [random.uniform(-c['P_tx_amplitude'], c['P_tx_amplitude']),
         random.uniform(-c['P_ty_amplitude'], c['P_ty_amplitude']),
         random.uniform(-c['P_tz_amplitude'], c['P_tz_amplitude'])]
    angles = [random.uniform(-c['P_Rx_amplitude'], c['P_Rx_amplitude']),
              random.uniform(-c['P_Ry_amplitude'], c['P_Ry_amplitude']),
              random.uniform(-c['P_Rz_amplitude'], c['P_Rz_amplitude'])]
    R = _angles2rotation_matrix(angles)
    P = np.eye(4, dtype=np.float64)
    P[:3, :3] = R
    P[:3, 3] = t
    return P, np.linalg.inv(P)


# ──────────────────────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────────────────────

CHUNK_SIZE = 200


class BenchmarkKITTIDataset(Dataset):
    """KITTI dataset for I2P benchmark evaluation.

    Supports two modes via ``frame_mode``:

    * ``'same'``  — same-frame LiDAR + image (classic random-perturbation GT).
    * ``'cross'`` — cross-frame: frame *i* LiDAR + frame *j* image, GT is
      the real relative camera pose between the two frames.
    """

    def __init__(
        self,
        data_root: str = 'data/KITTI_processed/dataset',
        test_seqs: tuple = (9, 10),
        cameras: tuple = ('2',),
        frame_mode: str = 'same',
        max_frame_gap: int = 40,
        max_dist: float = 10.0,
        seed: int = 2024,
    ):
        """
        Args:
            data_root:      path to KITTI_processed/dataset/
            test_seqs:      KITTI odometry sequences to use (default: 9, 10)
            cameras:        camera keys ('2' = P2, '3' = P3)
            frame_mode:     'same' or 'cross'
            max_frame_gap:  (cross only) max frame index difference |i−j|
            max_dist:       (cross only) max translation distance (m) between poses
            seed:           deterministic seed for random-one pair selection
        """
        self.data_root = data_root
        self.seq_dir = os.path.join(data_root, 'sequences')
        self.calib = KittiCalibHelper(data_root)
        self.frame_mode = frame_mode

        if frame_mode == 'cross':
            self.samples = self._build_cross_index(
                test_seqs, cameras, max_frame_gap, max_dist, seed=seed,
            )
        else:
            self.samples = self._build_same_index(test_seqs, cameras)

        print(f'[BenchmarkKITTI] {len(self.samples)} samples '
              f'(seqs={test_seqs}, cams={cameras}, mode={frame_mode}, '
              f'sampling=random_one, seed={seed})')

    # ------------------------------------------------------------------
    #  Index builders
    # ------------------------------------------------------------------

    def _build_same_index(self, test_seqs, cameras):
        """Build flat index: one sample per (frame, camera)."""
        samples = []
        for seq in test_seqs:
            chunk_dirs = sorted([
                d for d in os.listdir(self.seq_dir)
                if d.startswith(f'{seq:02d}_')
            ])
            for chunk_name in chunk_dirs:
                chunk_path = os.path.join(self.seq_dir, chunk_name)
                lidar_dir = os.path.join(chunk_path, 'lidar')
                if not os.path.isdir(lidar_dir):
                    continue
                n_frames = len([f for f in os.listdir(lidar_dir) if f.endswith('.npy')])
                _, seg_str = chunk_name.split('_')
                seg_idx = int(seg_str)
                for fi in range(n_frames):
                    frame_global = seg_idx * CHUNK_SIZE + fi
                    frame_name = f'{frame_global:06d}'
                    for cam in cameras:
                        samples.append((chunk_path, seq, frame_name, cam))
        return samples

    def _build_cross_index(
        self,
        test_seqs,
        cameras,
        max_frame_gap,
        max_dist,
        seed=2024,
    ):
        """Build cross-frame pair index.

        For every frame *i* in the evaluation chunks, search within
        ``[i−max_frame_gap, i+max_frame_gap]`` for frames *j* whose pose
        is ``d ≤ max_dist`` away.  Each valid (i, j, cam) triple
        becomes one sample.

        Poses are the cam0-to-world matrices stored under
        ``data_root/poses/{seq}/{frame}.npy``.
        """
        rng = random.Random(seed)
        poses_root = os.path.join(self.data_root, 'poses')
        samples = []

        for seq in test_seqs:
            # Collect all evaluation frame indices for this sequence
            chunk_dirs = sorted([
                d for d in os.listdir(self.seq_dir)
                if d.startswith(f'{seq:02d}_')
            ])

            # Map global_frame → chunk_path (for loading data)
            frame_to_chunk = {}
            eval_frames = []
            for chunk_name in chunk_dirs:
                chunk_path = os.path.join(self.seq_dir, chunk_name)
                lidar_dir = os.path.join(chunk_path, 'lidar')
                if not os.path.isdir(lidar_dir):
                    continue
                n_frames = len([f for f in os.listdir(lidar_dir) if f.endswith('.npy')])
                _, seg_str = chunk_name.split('_')
                seg_idx = int(seg_str)
                for fi in range(n_frames):
                    gf = seg_idx * CHUNK_SIZE + fi
                    eval_frames.append(gf)
                    frame_to_chunk[gf] = chunk_path

            eval_frames_set = set(eval_frames)

            # Pre-load poses for this sequence (only frames that appear in eval)
            pose_cache = {}
            seq_pose_dir = os.path.join(poses_root, f'{seq:02d}')
            for gf in eval_frames:
                pose_path = os.path.join(seq_pose_dir, f'{gf:06d}.npy')
                if os.path.exists(pose_path):
                    pose_cache[gf] = np.load(pose_path).astype(np.float64)

            # Build pairs: for each frame i, randomly choose one valid frame j
            # in the local window without replacement (within this sampling step).
            for gf_i in eval_frames:
                if gf_i not in pose_cache:
                    continue
                pose_i = pose_cache[gf_i]
                t_i = pose_i[:3, 3]

                candidate_js = []
                for gf_j in range(gf_i - max_frame_gap, gf_i + max_frame_gap + 1):
                    if gf_j == gf_i:
                        continue
                    if gf_j not in eval_frames_set or gf_j not in pose_cache:
                        continue
                    pose_j = pose_cache[gf_j]
                    dist = float(np.linalg.norm(pose_j[:3, 3] - t_i))
                    if dist > max_dist:
                        continue
                    candidate_js.append(gf_j)

                if not candidate_js:
                    continue

                rng.shuffle(candidate_js)
                best_j = candidate_js[0]

                for cam in cameras:
                    # (pc_chunk, img_chunk, seq, frame_i, frame_j, cam)
                    samples.append((
                        frame_to_chunk[gf_i],
                        frame_to_chunk[best_j],
                        seq,
                        f'{gf_i:06d}',
                        f'{best_j:06d}',
                        cam,
                    ))

        return samples

    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.frame_mode == 'cross':
            return self._getitem_cross(idx)
        else:
            return self._getitem_same(idx)

    # ------------------------------------------------------------------
    #  Same-frame mode
    # ------------------------------------------------------------------

    def _getitem_same(self, idx):
        chunk_path, seq, frame_name, cam = self.samples[idx]
        frame_idx = int(frame_name)

        # --- Point cloud (N, 3): [x,y,z] ---
        lid_path = os.path.join(chunk_path, 'lidar', f'{frame_name}.npy')
        pc = np.load(lid_path)
        if pc.ndim == 2 and pc.shape[1] > 3:
            pc = pc[:, :3]  # strip intensity/extra columns (data/intensity format)

        # --- Intensity + normals (N, 4): [intensity, nx, ny, nz] ---
        # Optional: data/intensity layout has no intensity_normals subdir.
        int_norm_path = os.path.join(chunk_path, 'intensity_normals', f'{frame_name}.npy')
        if os.path.exists(int_norm_path):
            int_norm = np.load(int_norm_path)
            intensity = int_norm[:, 0].astype(np.float32)  # (N,)
            normals = int_norm[:, 1:].astype(np.float32)   # (N, 3)
        else:
            intensity = np.zeros(len(pc), dtype=np.float32)
            normals = np.zeros((len(pc), 3), dtype=np.float32)

        # --- Calibration ---
        K = self.calib.get_matrix(seq, f'P{cam}_K').copy()
        P_cam = self.calib.get_matrix(seq, f'P{cam}')
        Tr = self.calib.get_matrix(seq, 'Tr')
        lidar2cam = (P_cam @ Tr).astype(np.float64)

        # --- Pose for the (potentially) accumulated reference frame.  Same-mode
        # keeps frame_i == frame_j so we always read the pose for ``frame_idx``.
        pose_path = os.path.join(self.data_root, 'poses', f'{seq:02d}',
                                 f'{frame_name}.npy')
        if os.path.exists(pose_path):
            pose_i = np.load(pose_path).astype(np.float64)
        else:
            pose_i = np.eye(4, dtype=np.float64)

        # --- Pre-transform to camera frame ---
        R_l2c = lidar2cam[:3, :3]
        t_l2c = lidar2cam[:3, 3:]
        pc_cam = (R_l2c @ pc.T + t_l2c).T.astype(np.float32)       # (N, 3)
        normals_cam = (R_l2c @ normals.T).T.astype(np.float32)     # (N, 3)

        # --- Random perturbation (unified across methods) ---
        P_random, P_inv = generate_random_transform()

        # --- Image / depth paths ---
        img_path = os.path.join(chunk_path, f'image_{cam}', f'{frame_name}.png')
        depth_path = os.path.join(chunk_path, f'depth_{cam}', f'{frame_name}.npy')

        return {
            'pc': pc,                        # (N, 3) float32, velodyne frame
            'pc_cam': pc_cam,                # (N, 3) float32, camera frame
            'intensity': intensity,          # (N,) float32, reflectance ∈ [0,1]
            'normals': normals,              # (N, 3) float32, velodyne frame
            'normals_cam': normals_cam,      # (N, 3) float32, camera frame
            'img_path': img_path,            # str
            'depth_path': depth_path,        # str, depth map for same-frame camera
            'K': K.astype(np.float64),       # (3, 3) float64, camera intrinsics
            'lidar2cam': lidar2cam,          # (4, 4) float64, P_cam @ Tr
            'P_random': P_random,            # (4, 4) float64, random perturbation
            'gt_pose': P_inv,                # (4, 4) float64, inv(P_random) = GT
            'frame_mode': 'same',
            'dataset': 'KITTI',
            'label': f'{os.path.basename(chunk_path)}_{frame_name}_P{cam}',
            # ---- Raw calibration / pose metadata (used by DeepI2P to
            # rebuild the original ``Pji @ Pc`` GT formula) ----
            'seq': int(seq),
            'frame_idx': frame_idx,
            'pose_i': pose_i,                # (4, 4) float64, cam0 → world
            'Tr': Tr.astype(np.float64),     # (4, 4) float64, velo → cam0
            'P_cam': P_cam.astype(np.float64),  # (4, 4) float64, cam0 → camX
        }

    # ------------------------------------------------------------------
    #  Cross-frame mode
    # ------------------------------------------------------------------

    def _getitem_cross(self, idx):
        pc_chunk, img_chunk, seq, frame_i, frame_j, cam = self.samples[idx]

        # --- Frame i: point cloud ---
        lid_path = os.path.join(pc_chunk, 'lidar', f'{frame_i}.npy')
        pc = np.load(lid_path)
        if pc.ndim == 2 and pc.shape[1] > 3:
            pc = pc[:, :3]  # strip intensity/extra columns (data/intensity format)

        int_norm_path = os.path.join(pc_chunk, 'intensity_normals', f'{frame_i}.npy')
        if os.path.exists(int_norm_path):
            int_norm = np.load(int_norm_path)
            intensity = int_norm[:, 0].astype(np.float32)
            normals = int_norm[:, 1:].astype(np.float32)
        else:
            intensity = np.zeros(len(pc), dtype=np.float32)
            normals = np.zeros((len(pc), 3), dtype=np.float32)

        # --- Frame j: image + depth ---
        img_path = os.path.join(img_chunk, f'image_{cam}', f'{frame_j}.png')
        depth_path = os.path.join(img_chunk, f'depth_{cam}', f'{frame_j}.npy')

        # --- Calibration (same for all frames in a sequence) ---
        K = self.calib.get_matrix(seq, f'P{cam}_K').copy()
        P_cam = self.calib.get_matrix(seq, f'P{cam}')
        Tr = self.calib.get_matrix(seq, 'Tr')

        # --- Poses: cam0-to-world ---
        poses_dir = os.path.join(self.data_root, 'poses', f'{seq:02d}')
        pose_i = np.load(os.path.join(poses_dir, f'{frame_i}.npy')).astype(np.float64)
        pose_j = np.load(os.path.join(poses_dir, f'{frame_j}.npy')).astype(np.float64)

        # --- Static calibration: velodyne → camX ---
        lidar2cam_static = (P_cam @ Tr).astype(np.float64)

        # --- Pre-transform PC to cam_i frame (camX at frame i) ---
        R_l2c = lidar2cam_static[:3, :3]
        t_l2c = lidar2cam_static[:3, 3:]
        pc_cam = (R_l2c @ pc.T + t_l2c).T.astype(np.float32)       # (N, 3)
        normals_cam = (R_l2c @ normals.T).T.astype(np.float32)     # (N, 3)

        # --- Cross-frame lidar2cam: velodyne_i → cam_j (for ZIL / DeepI2P) ---
        world2cam0_j = np.linalg.inv(pose_j)
        lidar2cam_cross = (P_cam @ world2cam0_j @ pose_i @ Tr).astype(np.float64)

        # --- GT relative pose: cam_i → cam_j (both in camX coordinates) ---
        # camX_i_to_world = pose_i @ inv(P_cam)
        # camX_j_to_world = pose_j @ inv(P_cam)
        # cam_i_to_cam_j  = inv(camX_j_to_world) @ camX_i_to_world
        #                 = P_cam @ inv(pose_j) @ pose_i @ inv(P_cam)
        P_cam_inv = np.linalg.inv(P_cam)
        gt_relative_pose = (P_cam @ world2cam0_j @ pose_i @ P_cam_inv).astype(np.float64)

        return {
            'pc': pc,                        # (N, 3) float32, velodyne frame (frame i)
            'pc_cam': pc_cam,                # (N, 3) float32, cam_i frame
            'intensity': intensity,          # (N,) float32
            'normals': normals,              # (N, 3) float32, velodyne frame
            'normals_cam': normals_cam,      # (N, 3) float32, cam_i frame
            'img_path': img_path,            # str, frame j image
            'depth_path': depth_path,        # str, frame j depth map
            'K': K.astype(np.float64),       # (3, 3) float64, camera intrinsics
            'lidar2cam': lidar2cam_cross,    # (4, 4) float64, velo_i → cam_j
            'gt_pose': gt_relative_pose,     # (4, 4) float64, cam_i → cam_j
            'frame_mode': 'cross',
            'dataset': 'KITTI',
            'label': f'{os.path.basename(pc_chunk)}_{frame_i}_to_{frame_j}_P{cam}',
            # ---- Raw calibration / pose metadata (used by DeepI2P to
            # rebuild the original ``Pji @ Pc`` GT formula) ----
            'seq': int(seq),
            'frame_idx': int(frame_i),       # global index of the LiDAR frame
            'frame_j_idx': int(frame_j),     # global index of the image frame
            'pose_i': pose_i,                # (4, 4) float64, cam0 → world
            'pose_j': pose_j,                # (4, 4) float64, cam0 → world
            'Tr': Tr.astype(np.float64),     # (4, 4) float64, velo → cam0
            'P_cam': P_cam.astype(np.float64),  # (4, 4) float64, cam0 → camX
        }
