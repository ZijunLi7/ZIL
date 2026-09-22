"""nuScenes scene-layout dataset for I2P benchmark evaluation.

Expected layout:
    data_root/
        test/
            <scene_token>/
                pc/    %06d.npy   -- (N, 3/4) or (3/4, N), xyz plus optional intensity
                img/   %06d.png
                depth/ %06d.npy
                cam/   %06d.npz   -- intrinsics, lidar2cam, cam2world
                intensity_normals/%06d.npy -- optional (N, 4), intensity + normals

The dataset mirrors the KITTI benchmark adapter: same mode returns one
frame with a random perturbation GT, and cross mode pairs frame i point
clouds with a nearby frame j image using real camera motion.
"""

import contextlib
import os
import random

import numpy as np
from torch.utils.data import Dataset

from .kitti import generate_random_transform


class BenchmarkNuscenesDataset(Dataset):
    """nuScenes benchmark dataset supporting same- and cross-frame evaluation."""

    def __init__(
        self,
        data_root='data/nuscenes_processed',
        split='test',
        frame_mode='same',
        max_frame_gap=40,
        max_dist=10.0,
        deterministic_perturbation=True,
        seed=2024,
    ):
        self.data_root_base = data_root
        self.data_root = os.path.join(data_root, split)
        self.split = split
        self.frame_mode = frame_mode
        self.max_frame_gap = int(max_frame_gap)
        self.max_dist = float(max_dist)
        self.deterministic_perturbation = bool(deterministic_perturbation)
        self.seed = int(seed)
        self._cam2world_cache = {}
        self._frame_cache = {}

        if frame_mode not in ('same', 'cross'):
            raise ValueError(f"Unknown Nuscenes frame_mode={frame_mode!r}")
        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(
                f'Nuscenes data directory not found: {self.data_root}')

        self.scenes = []
        self._frame_names = {}
        scenes = sorted(
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d))
        )
        for scene in scenes:
            names = self._discover_frame_names(scene)
            if names:
                self.scenes.append(scene)
                self._frame_names[scene] = names

        self._frame_pos = {
            (scene, name): i
            for scene, names in self._frame_names.items()
            for i, name in enumerate(names)
        }
        self.samples = [
            (scene, name)
            for scene in self.scenes
            for name in self._frame_names[scene]
        ]

        print(f'[BenchmarkNuscenes] {len(self.samples)} samples '
              f'(scenes={len(self.scenes)}, split={split}, mode={frame_mode}, '
              f'sampling=random_one, seed={seed}, max_frame_gap={max_frame_gap})')

    def _discover_frame_names(self, scene):
        base = os.path.join(self.data_root, scene)

        def stems(subdir, suffix):
            path = os.path.join(base, subdir)
            if not os.path.isdir(path):
                return set()
            return {
                os.path.splitext(f)[0]
                for f in os.listdir(path)
                if f.endswith(suffix)
            }

        common = (
            stems('pc', '.npy')
            & stems('img', '.png')
            & stems('depth', '.npy')
            & stems('cam', '.npz')
        )
        return sorted(common)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.frame_mode == 'cross':
            return self._getitem_cross(idx)
        return self._getitem_same(idx)

    def _load_cam(self, scene, name):
        path = os.path.join(self.data_root, scene, 'cam', f'{name}.npz')
        with np.load(path) as cam:
            intrinsics = cam['intrinsics'].astype(np.float64)
            lidar2cam = cam['lidar2cam'].astype(np.float64)
            cam2world = cam['cam2world'].astype(np.float64)
        return intrinsics, lidar2cam, cam2world

    def _get_cam2world(self, scene, name):
        key = (scene, name)
        if key not in self._cam2world_cache:
            self._cam2world_cache[key] = self._load_cam(scene, name)[2]
        return self._cam2world_cache[key]

    def _pick_cross_target(self, sample_idx, scene, name_i):
        names = self._frame_names[scene]
        i = self._frame_pos[(scene, name_i)]
        pose_i = self._get_cam2world(scene, name_i)
        t_i = pose_i[:3, 3]
        lo = max(0, i - self.max_frame_gap)
        hi = min(len(names), i + self.max_frame_gap + 1)

        candidates = []
        for j in range(lo, hi):
            if j == i:
                continue
            name_j = names[j]
            pose_j = self._get_cam2world(scene, name_j)
            dist = float(np.linalg.norm(pose_j[:3, 3] - t_i))
            if dist <= self.max_dist:
                candidates.append(name_j)

        if not candidates:
            raise ValueError(
                f'No cross-frame candidate for {scene}/{name_i} '
                f'(max_frame_gap={self.max_frame_gap}, max_dist={self.max_dist})'
            )

        rng = random.Random(self.seed + int(sample_idx))
        rng.shuffle(candidates)
        return candidates[0]

    def _load_frame(self, scene, name):
        key = (scene, name)
        if key in self._frame_cache:
            return self._frame_cache[key]

        base = os.path.join(self.data_root, scene)
        raw = np.load(os.path.join(base, 'pc', f'{name}.npy')).astype(np.float32)
        if raw.ndim != 2:
            raise ValueError(
                f'Expected pc array rank 2, got {raw.shape}: {scene}/{name}')
        if raw.shape[0] in (3, 4) and raw.shape[0] < raw.shape[1]:
            raw = raw.T
        if raw.shape[1] < 3:
            raise ValueError(
                f'Expected pc shape (N, >=3), got {raw.shape}: {scene}/{name}')

        pc = raw[:, :3].astype(np.float32)
        if raw.shape[1] >= 4:
            intensity = raw[:, 3].astype(np.float32)
        else:
            intensity = np.zeros(pc.shape[0], dtype=np.float32)

        normals = np.zeros_like(pc, dtype=np.float32)
        int_norm_path = os.path.join(base, 'intensity_normals', f'{name}.npy')
        if os.path.exists(int_norm_path):
            int_norm = np.load(int_norm_path).astype(np.float32)
            if int_norm.ndim == 2 and int_norm.shape[0] == 4 and int_norm.shape[0] < int_norm.shape[1]:
                int_norm = int_norm.T
            if int_norm.ndim != 2 or int_norm.shape[1] != 4:
                raise ValueError(
                    f'Expected intensity_normals shape (N, 4), got '
                    f'{int_norm.shape}: {int_norm_path}')
            if len(int_norm) != len(pc):
                raise ValueError(
                    f'Nuscenes point/normal count mismatch: pc={len(pc)}, '
                    f'intensity_normals={len(int_norm)}: {scene}/{name}')
            intensity = int_norm[:, 0].astype(np.float32)
            normals = int_norm[:, 1:4].astype(np.float32)

        img_path = os.path.join(base, 'img', f'{name}.png')
        depth_path = os.path.join(base, 'depth', f'{name}.npy')
        intrinsics, lidar2cam, cam2world = self._load_cam(scene, name)
        frame = (
            pc, intensity, normals, img_path, depth_path, intrinsics,
            lidar2cam, cam2world,
        )
        self._frame_cache[key] = frame
        return frame

    @staticmethod
    def _to_camera_frame(pc, normals, lidar2cam):
        pc_cam = (pc @ lidar2cam[:3, :3].T + lidar2cam[:3, 3]).astype(np.float32)
        normals_cam = (normals @ lidar2cam[:3, :3].T).astype(np.float32)
        return pc_cam, normals_cam

    @contextlib.contextmanager
    def _temporary_random_seed(self, seed):
        state = random.getstate()
        random.seed(seed)
        try:
            yield
        finally:
            random.setstate(state)

    def _generate_same_frame_transform(self, idx):
        if not self.deterministic_perturbation:
            return generate_random_transform()
        with self._temporary_random_seed(int(idx)):
            return generate_random_transform()

    def _getitem_same(self, idx):
        scene, name = self.samples[idx]
        pc, intensity, normals, img_path, depth_path, K, lidar2cam, cam2world = \
            self._load_frame(scene, name)

        pc_cam, normals_cam = self._to_camera_frame(pc, normals, lidar2cam)
        perturbation, gt_pose = self._generate_same_frame_transform(idx)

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
            'P_random': perturbation,
            'gt_pose': gt_pose,
            'frame_mode': 'same',
            'dataset': 'Nuscenes',
            'scene': scene,
            'idx': name,
            'sample_index': idx,
            'cam2world': cam2world,
            'label': f'{scene}_{name}',
        }

    def _getitem_cross(self, idx):
        scene, name_i = self.samples[idx]
        name_j = self._pick_cross_target(idx, scene, name_i)

        pc, intensity, normals, _, _, _, lidar2cam_i, cam2world_i = \
            self._load_frame(scene, name_i)
        _, _, _, img_path, depth_path, K_j, _, cam2world_j = \
            self._load_frame(scene, name_j)

        pc_cam, normals_cam = self._to_camera_frame(pc, normals, lidar2cam_i)
        world2cam_j = np.linalg.inv(cam2world_j)

        return {
            'pc': pc,
            'pc_cam': pc_cam,
            'intensity': intensity,
            'normals': normals,
            'normals_cam': normals_cam,
            'img_path': img_path,
            'depth_path': depth_path,
            'K': K_j,
            'lidar2cam': (world2cam_j @ cam2world_i @ lidar2cam_i).astype(np.float64),
            'gt_pose': (world2cam_j @ cam2world_i).astype(np.float64),
            'frame_mode': 'cross',
            'dataset': 'Nuscenes',
            'scene': scene,
            'idx': name_i,
            'frame_j_idx': name_j,
            'sample_index': idx,
            'cam2world_i': cam2world_i,
            'cam2world_j': cam2world_j,
            'label': f'{scene}_{name_i}_to_{name_j}',
        }
