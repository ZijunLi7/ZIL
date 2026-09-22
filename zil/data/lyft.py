"""
Flat per-frame Lyft Level5 dataset for I2P benchmark evaluation.

Data layout expected (from preprocess_lyft.py):
    data_root/
        {split}/
            <scene_token>/
                pc/    %06d.npy   -- (N, 3) [x, y, z]
                intensity_normals/%06d.npy -- (N, 4) [intensity,nx,ny,nz]
                img/   %06d.png
                depth/ %06d.npy
                cam/   %06d.npz   -- intrinsics, lidar2cam, cam2world

Output interface matches BenchmarkKITTIDataset / BenchmarkOxfordDataset:
    pc, pc_cam, intensity, normals, normals_cam, img_path, depth_path,
    K, lidar2cam, gt_pose, frame_mode, dataset, label
"""

import os
import random

import numpy as np
from torch.utils.data import Dataset

from .kitti import generate_random_transform


class BenchmarkLyftDataset(Dataset):
    """Lyft dataset for I2P benchmark evaluation.

    Supports two modes via ``frame_mode``:

    * ``'same'``  -- same-frame LiDAR + image with random perturbation GT.
    * ``'cross'`` -- frame i LiDAR + frame j image with real relative pose GT.
    """

    def __init__(
        self,
        data_root: str = 'data/lyft_processed',
        split: str = 'test',
        frame_mode: str = 'same',
        max_frame_gap: int = 40,
        max_dist: float = 10.0,
        seed: int = 2024,
    ):
        self.data_root = os.path.join(data_root, split)
        self.frame_mode = frame_mode

        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(f'Lyft data directory not found: {self.data_root}')

        self.scenes = sorted([
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d))
        ])

        self._n_frames = {}
        for scene in self.scenes:
            pc_dir = os.path.join(self.data_root, scene, 'pc')
            if os.path.isdir(pc_dir):
                self._n_frames[scene] = len([
                    f for f in os.listdir(pc_dir) if f.endswith('.npy')
                ])
            else:
                self._n_frames[scene] = 0

        if frame_mode == 'cross':
            self.samples = self._build_cross_index(
                max_frame_gap,
                max_dist,
                seed=seed,
            )
        else:
            self.samples = self._build_same_index()

        print(f'[BenchmarkLyft] {len(self.samples)} samples '
              f'(scenes={len(self.scenes)}, split={split}, mode={frame_mode}, '
              f'sampling=random_one, seed={seed})')

    def _build_same_index(self):
        samples = []
        for scene in self.scenes:
            for fi in range(self._n_frames[scene]):
                samples.append((scene, fi))
        return samples

    def _build_cross_index(
        self,
        max_frame_gap,
        max_dist,
        seed=2024,
    ):
        rng = random.Random(seed)
        samples = []

        for scene in self.scenes:
            n = self._n_frames[scene]
            cam_dir = os.path.join(self.data_root, scene, 'cam')

            pose_cache = {}
            for fi in range(n):
                npz_path = os.path.join(cam_dir, f'{fi:06d}.npz')
                if os.path.exists(npz_path):
                    cam_data = np.load(npz_path)
                    pose_cache[fi] = cam_data['cam2world'].astype(np.float64)

            for fi in range(n):
                if fi not in pose_cache:
                    continue
                t_i = pose_cache[fi][:3, 3]

                candidate_js = []
                for fj in range(max(0, fi - max_frame_gap),
                                min(n, fi + max_frame_gap + 1)):
                    if fj == fi or fj not in pose_cache:
                        continue
                    dist = float(np.linalg.norm(pose_cache[fj][:3, 3] - t_i))
                    if dist > max_dist:
                        continue
                    candidate_js.append(fj)

                if not candidate_js:
                    continue

                rng.shuffle(candidate_js)
                samples.append((scene, fi, candidate_js[0]))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.frame_mode == 'cross':
            return self._getitem_cross(idx)
        return self._getitem_same(idx)

    def _load_frame(self, scene, frame_idx):
        name = f'{frame_idx:06d}'
        base = os.path.join(self.data_root, scene)

        pc_raw = np.load(os.path.join(base, 'pc', f'{name}.npy')).astype(np.float32)
        if pc_raw.shape[0] == 3 and pc_raw.shape[0] < pc_raw.shape[1]:
            pc_raw = pc_raw.T
        if pc_raw.ndim != 2 or pc_raw.shape[1] != 3:
            raise ValueError(f'Expected pc shape (N, 3), got {pc_raw.shape}: {scene}/{name}')
        pc = pc_raw.astype(np.float32)

        int_norm_path = os.path.join(base, 'intensity_normals', f'{name}.npy')
        int_norm = np.load(int_norm_path).astype(np.float32)
        if int_norm.shape[0] == 4 and int_norm.shape[0] < int_norm.shape[1]:
            int_norm = int_norm.T
        if int_norm.ndim != 2 or int_norm.shape[1] != 4:
            raise ValueError(f'Expected intensity_normals shape (N, 4), got {int_norm.shape}: {int_norm_path}')
        if int_norm.shape[0] != pc.shape[0]:
            raise ValueError(
                f'Point/normal count mismatch for {scene}/{name}: '
                f'pc={pc.shape[0]}, intensity_normals={int_norm.shape[0]}'
            )
        intensity = int_norm[:, 0].astype(np.float32)
        normals = int_norm[:, 1:4].astype(np.float32)

        img_path = os.path.join(base, 'img', f'{name}.png')
        depth_path = os.path.join(base, 'depth', f'{name}.npy')

        cam_data = np.load(os.path.join(base, 'cam', f'{name}.npz'))
        K = cam_data['intrinsics'].astype(np.float64)
        lidar2cam = cam_data['lidar2cam'].astype(np.float64)
        cam2world = cam_data['cam2world'].astype(np.float64)

        return pc, intensity, normals, img_path, depth_path, K, lidar2cam, cam2world

    def _getitem_same(self, idx):
        scene, fi = self.samples[idx]
        pc, intensity, normals, img_path, depth_path, K, lidar2cam, _cam2world = \
            self._load_frame(scene, fi)

        R_l2c = lidar2cam[:3, :3]
        t_l2c = lidar2cam[:3, 3:]
        pc_cam = (R_l2c @ pc.T + t_l2c).T.astype(np.float32)
        normals_cam = (R_l2c @ normals.T).T.astype(np.float32)

        P_random, P_inv = generate_random_transform()

        return {
            'pc': pc,
            'pc_cam': pc_cam,
            'intensity': intensity,
            'normals': normals,
            'normals_cam': normals_cam,
            'img_path': img_path,
            'depth_path': depth_path,
            'K': K,
            'lidar2cam': lidar2cam,
            'P_random': P_random,
            'gt_pose': P_inv,
            'frame_mode': 'same',
            'dataset': 'Lyft',
            'label': f'{scene}_{fi:06d}',
        }

    def _getitem_cross(self, idx):
        scene, fi, fj = self.samples[idx]

        pc_i, intensity_i, normals_i, _, _, _, lidar2cam_i, cam2world_i = \
            self._load_frame(scene, fi)
        _, _, _, img_path_j, depth_path_j, K_j, _, cam2world_j = \
            self._load_frame(scene, fj)

        R_l2c = lidar2cam_i[:3, :3]
        t_l2c = lidar2cam_i[:3, 3:]
        pc_cam = (R_l2c @ pc_i.T + t_l2c).T.astype(np.float32)
        normals_cam = (R_l2c @ normals_i.T).T.astype(np.float32)

        world2cam_j = np.linalg.inv(cam2world_j)
        lidar2cam_cross = (world2cam_j @ cam2world_i @ lidar2cam_i).astype(np.float64)
        gt_relative_pose = (world2cam_j @ cam2world_i).astype(np.float64)

        return {
            'pc': pc_i,
            'pc_cam': pc_cam,
            'intensity': intensity_i,
            'normals': normals_i,
            'normals_cam': normals_cam,
            'img_path': img_path_j,
            'depth_path': depth_path_j,
            'K': K_j,
            'lidar2cam': lidar2cam_cross,
            'gt_pose': gt_relative_pose,
            'frame_mode': 'cross',
            'dataset': 'Lyft',
            'label': f'{scene}_{fi:06d}_to_{fj:06d}',
        }
