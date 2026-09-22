"""
Flat per-frame KITTI-360 dataset for I2P benchmark evaluation.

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

Data layout expected (from preprocess_kitti360.py):
    data_root/
        {split}/                                  — 'train' or 'test'
            {seq_name}_{chunk_idx:03d}/
                {idx:05d}.npy                     — (N, 3) velodyne frame
                {idx:05d}_intensity_normals.npy   — (N, 4) [intensity,nx,ny,nz]
                {idx:05d}_0.jpg                   — cam00 rectified image
                {idx:05d}_0.exr                   — cam00 sparse depth
                {idx:05d}_0.npz                   — cam00 {intrinsics, cam2world, lidar2cam}
                {idx:05d}_1.jpg                   — cam01 rectified image
                {idx:05d}_1.exr                   — cam01 sparse depth
                {idx:05d}_1.npz                   — cam01 {intrinsics, cam2world, lidar2cam}
                frame_mapping.npy

Coordinate conventions:
    * Point cloud is stored in **velodyne frame** (same as KITTI).
    * ``lidar2cam`` in the npz is the static velo→rectified_camera transform.
    * ``cam2world`` maps rectified camera → world.
    * ``intrinsics`` is the 3×3 camera matrix at stored image resolution.

Output interface matches BenchmarkKITTIDataset / BenchmarkOxfordDataset:
    pc, pc_cam, intensity, normals, normals_cam, img_path, depth_path,
    K, lidar2cam, gt_pose, frame_mode, dataset, label
"""

import os
import random

import numpy as np
from torch.utils.data import Dataset

from .kitti import generate_random_transform


CHUNK_SIZE = 200

# Default test sequences (matches preprocess_kitti360.py)
DEFAULT_TEST_SEQS = (
    '2013_05_28_drive_0009_sync',
    '2013_05_28_drive_0010_sync',
)


class BenchmarkKITTI360Dataset(Dataset):
    """KITTI-360 dataset for I2P benchmark evaluation.

    Supports two modes via ``frame_mode``:

    * ``'same'``  — same-frame LiDAR + image (classic random-perturbation GT).
    * ``'cross'`` — cross-frame: frame *i* LiDAR + frame *j* image, GT is
      the real relative camera pose between the two frames.
    """

    def __init__(
        self,
        data_root: str = 'data/kitti360_processed',
        split: str = 'test',
        test_seqs: tuple = DEFAULT_TEST_SEQS,
        cameras: tuple = ('0',),
        frame_mode: str = 'same',
        max_frame_gap: int = 40,
        max_dist: float = 10.0,
        seed: int = 2024,
    ):
        """
        Args:
            data_root:      path to kitti360_processed/
            split:          subfolder name ('train', 'test')
            test_seqs:      KITTI-360 sequence name prefixes to use
            cameras:        camera indices ('0' = cam00, '1' = cam01)
            frame_mode:     'same' or 'cross'
            max_frame_gap:  (cross only) max frame index difference |i−j|
            max_dist:       (cross only) max translation distance (m) between poses
        """
        self.data_root = os.path.join(data_root, split)
        self.frame_mode = frame_mode

        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(
                f'KITTI-360 data directory not found: {self.data_root}')

        if frame_mode == 'cross':
            self.samples = self._build_cross_index(
                test_seqs, cameras, max_frame_gap, max_dist, seed=seed,
            )
        else:
            self.samples = self._build_same_index(test_seqs, cameras)

        print(f'[BenchmarkKITTI360] {len(self.samples)} samples '
              f'(seqs={test_seqs}, cams={cameras}, mode={frame_mode}, '
              f'sampling=random_one, seed={seed})')

    # ------------------------------------------------------------------
    #  Discover chunks for a sequence
    # ------------------------------------------------------------------

    def _discover_chunks(self, seq_name):
        """Find all chunk directories for a sequence, sorted by chunk index.

        Returns list of (chunk_path, chunk_idx, n_frames).
        """
        chunks = []
        prefix = seq_name + '_'
        for d in sorted(os.listdir(self.data_root)):
            if not d.startswith(prefix):
                continue
            suffix = d[len(prefix):]
            if not suffix.isdigit():
                continue
            chunk_idx = int(suffix)
            chunk_path = os.path.join(self.data_root, d)
            if not os.path.isdir(chunk_path):
                continue
            # Count lidar frames: {idx:05d}.npy (5-digit name, no underscore)
            n_frames = len([
                f for f in os.listdir(chunk_path)
                if f.endswith('.npy')
                and os.path.splitext(f)[0].isdigit()
                and len(os.path.splitext(f)[0]) == 5
            ])
            chunks.append((chunk_path, chunk_idx, n_frames))
        return chunks

    # ------------------------------------------------------------------
    #  Index builders
    # ------------------------------------------------------------------

    def _build_same_index(self, test_seqs, cameras):
        """Build flat index: one sample per (frame, camera)."""
        samples = []
        for seq in test_seqs:
            for chunk_path, chunk_idx, n_frames in self._discover_chunks(seq):
                for fi in range(n_frames):
                    for cam in cameras:
                        samples.append((chunk_path, fi, cam, seq))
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

        For every frame *i*, search within ``[i-max_frame_gap, i+max_frame_gap]``
        and randomly pick one frame *j* whose translation distance is
        below ``max_dist``.
        """
        rng = random.Random(seed)
        samples = []

        for seq in test_seqs:
            chunks = self._discover_chunks(seq)
            if not chunks:
                continue

            # Build global frame list
            frame_info = {}   # gf → (chunk_path, in_chunk_idx)
            pose_cache = {}   # gf → cam2world (4×4)
            eval_frames = []

            for chunk_path, chunk_idx, n_frames in chunks:
                for fi in range(n_frames):
                    gf = chunk_idx * CHUNK_SIZE + fi
                    frame_info[gf] = (chunk_path, fi)
                    eval_frames.append(gf)
                    # Load pose from cam '0' npz (world frame is shared)
                    npz_path = os.path.join(chunk_path, f'{fi:05d}_0.npz')
                    if os.path.exists(npz_path):
                        cam_data = np.load(npz_path)
                        pose_cache[gf] = cam_data['cam2world'].astype(np.float64)

            eval_frames_set = set(eval_frames)

            # For each frame i, randomly choose one valid partner j.
            for gf_i in eval_frames:
                if gf_i not in pose_cache:
                    continue
                t_i = pose_cache[gf_i][:3, 3]

                candidate_js = []
                for gf_j in range(gf_i - max_frame_gap, gf_i + max_frame_gap + 1):
                    if gf_j == gf_i:
                        continue
                    if gf_j not in eval_frames_set or gf_j not in pose_cache:
                        continue
                    dist = float(np.linalg.norm(pose_cache[gf_j][:3, 3] - t_i))
                    if dist > max_dist:
                        continue
                    candidate_js.append(gf_j)

                if not candidate_js:
                    continue

                rng.shuffle(candidate_js)
                best_j = candidate_js[0]

                chunk_path_i, fi_i = frame_info[gf_i]
                chunk_path_j, fi_j = frame_info[best_j]
                for cam in cameras:
                    samples.append((
                        chunk_path_i, fi_i,
                        chunk_path_j, fi_j,
                        cam, seq,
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
        chunk_path, fi, cam, seq = self.samples[idx]
        name = f'{fi:05d}'

        # --- Point cloud (N, 3): velodyne frame ---
        pc = np.load(os.path.join(chunk_path, f'{name}.npy')).astype(np.float32)
        if pc.shape[0] == 3:
            pc = pc.T
        if pc.ndim == 2 and pc.shape[1] > 3:
            pc = pc[:, :3]  # strip extra columns (e.g. intensity)

        # --- Intensity + normals (N, 4): [intensity, nx, ny, nz] ---
        # Optional: some data layouts omit intensity_normals.
        int_norm_path = os.path.join(chunk_path, f'{name}_intensity_normals.npy')
        if os.path.exists(int_norm_path):
            int_norm = np.load(int_norm_path).astype(np.float32)
            if int_norm.shape[0] == 4:
                int_norm = int_norm.T
            intensity = int_norm[:, 0]   # (N,)
            normals = int_norm[:, 1:]    # (N, 3)
        else:
            intensity = np.zeros(len(pc), dtype=np.float32)
            normals = np.zeros((len(pc), 3), dtype=np.float32)

        # --- Calibration from per-frame npz ---
        cam_data = np.load(os.path.join(chunk_path, f'{name}_{cam}.npz'))
        K = cam_data['intrinsics'].astype(np.float64)          # (3, 3)
        lidar2cam = cam_data['lidar2cam'].astype(np.float64)   # (4, 4)

        # --- Pre-transform to camera frame ---
        R_l2c = lidar2cam[:3, :3]
        t_l2c = lidar2cam[:3, 3:]
        pc_cam = (R_l2c @ pc.T + t_l2c).T.astype(np.float32)       # (N, 3)
        normals_cam = (R_l2c @ normals.T).T.astype(np.float32)     # (N, 3)

        # --- Random perturbation (shared across all methods) ---
        P_random, P_inv = generate_random_transform()

        # --- Image / depth paths ---
        img_path = os.path.join(chunk_path, f'{name}_{cam}.jpg')
        depth_path = os.path.join(chunk_path, f'{name}_{cam}.exr')

        return {
            'pc': pc,                        # (N, 3) float32, velodyne frame
            'pc_cam': pc_cam,                # (N, 3) float32, camera frame
            'intensity': intensity,          # (N,) float32, reflectance
            'normals': normals,              # (N, 3) float32, velodyne frame
            'normals_cam': normals_cam,      # (N, 3) float32, camera frame
            'img_path': img_path,            # str
            'depth_path': depth_path,        # str
            'K': K,                          # (3, 3) float64, camera intrinsics
            'lidar2cam': lidar2cam,          # (4, 4) float64, velo → rectified cam
            'P_random': P_random,            # (4, 4) float64, random perturbation
            'gt_pose': P_inv,                # (4, 4) float64, inv(P_random) = GT
            'frame_mode': 'same',
            'dataset': 'KITTI360',
            'label': f'{os.path.basename(chunk_path)}_{name}_cam{cam}',
        }

    # ------------------------------------------------------------------
    #  Cross-frame mode
    # ------------------------------------------------------------------

    def _getitem_cross(self, idx):
        chunk_path_i, fi_i, chunk_path_j, fi_j, cam, seq = self.samples[idx]
        name_i = f'{fi_i:05d}'
        name_j = f'{fi_j:05d}'

        # --- Frame i: point cloud ---
        pc = np.load(os.path.join(chunk_path_i, f'{name_i}.npy')).astype(np.float32)
        if pc.shape[0] == 3:
            pc = pc.T
        if pc.ndim == 2 and pc.shape[1] > 3:
            pc = pc[:, :3]  # strip extra columns (e.g. intensity)

        int_norm_path = os.path.join(chunk_path_i, f'{name_i}_intensity_normals.npy')
        if os.path.exists(int_norm_path):
            int_norm = np.load(int_norm_path).astype(np.float32)
            if int_norm.shape[0] == 4:
                int_norm = int_norm.T
            intensity = int_norm[:, 0]
            normals = int_norm[:, 1:]
        else:
            intensity = np.zeros(len(pc), dtype=np.float32)
            normals = np.zeros((len(pc), 3), dtype=np.float32)

        # --- Frame i calibration ---
        cam_data_i = np.load(os.path.join(chunk_path_i, f'{name_i}_{cam}.npz'))
        lidar2cam_static = cam_data_i['lidar2cam'].astype(np.float64)   # (4, 4)
        cam2world_i = cam_data_i['cam2world'].astype(np.float64)        # (4, 4)

        # --- Frame j: image calibration ---
        cam_data_j = np.load(os.path.join(chunk_path_j, f'{name_j}_{cam}.npz'))
        K_j = cam_data_j['intrinsics'].astype(np.float64)              # (3, 3)
        cam2world_j = cam_data_j['cam2world'].astype(np.float64)       # (4, 4)

        # --- Pre-transform PC to cam_i frame ---
        R_l2c = lidar2cam_static[:3, :3]
        t_l2c = lidar2cam_static[:3, 3:]
        pc_cam = (R_l2c @ pc.T + t_l2c).T.astype(np.float32)       # (N, 3)
        normals_cam = (R_l2c @ normals.T).T.astype(np.float32)     # (N, 3)

        # --- Cross-frame lidar2cam: velo_i → cam_j ---
        # Chain: velo → cam_i (lidar2cam_static) → world (cam2world_i)
        #        → cam_j (inv(cam2world_j))
        world2cam_j = np.linalg.inv(cam2world_j)
        lidar2cam_cross = (world2cam_j @ cam2world_i @ lidar2cam_static).astype(np.float64)

        # --- GT relative pose: cam_i → cam_j ---
        # KITTI-360 uses a single rectified camera coordinate system per camera
        # index (no cam0/camX distinction like KITTI), so:
        #   cam_i_to_cam_j = inv(cam2world_j) @ cam2world_i
        gt_relative_pose = (world2cam_j @ cam2world_i).astype(np.float64)

        # --- Image / depth paths (frame j) ---
        img_path = os.path.join(chunk_path_j, f'{name_j}_{cam}.jpg')
        depth_path = os.path.join(chunk_path_j, f'{name_j}_{cam}.exr')

        return {
            'pc': pc,                        # (N, 3) float32, velodyne frame (frame i)
            'pc_cam': pc_cam,                # (N, 3) float32, cam_i frame
            'intensity': intensity,          # (N,) float32
            'normals': normals,              # (N, 3) float32, velodyne frame
            'normals_cam': normals_cam,      # (N, 3) float32, cam_i frame
            'img_path': img_path,            # str, frame j image
            'depth_path': depth_path,        # str, frame j depth map
            'K': K_j,                        # (3, 3) float64, frame j intrinsics
            'lidar2cam': lidar2cam_cross,    # (4, 4) float64, velo_i → cam_j
            'gt_pose': gt_relative_pose,     # (4, 4) float64, cam_i → cam_j
            'frame_mode': 'cross',
            'dataset': 'KITTI360',
            'label': f'{os.path.basename(chunk_path_i)}_{name_i}_to_'
                     f'{os.path.basename(chunk_path_j)}_{name_j}_cam{cam}',
        }
