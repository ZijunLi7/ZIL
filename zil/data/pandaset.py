"""Flat PandaSet dataset for image-to-point benchmark evaluation.

Expected layout is
``pandaset_processed/{split}/{sequence}/{pc,intensity_normals,img,depth,cam}``.
The preprocessor stores points and normals in the official static-calibration
``main_pandar64`` frame (left, back, up).  This loader rotates them to the
benchmark's KITTI-compatible FLU convention and updates ``lidar2cam`` in
lock-step.  Consequently, methods that consume camera-frame points and methods
that consume FLU LiDAR points receive geometrically equivalent inputs.
"""

import os
import random

import numpy as np
from torch.utils.data import Dataset

from .kitti import generate_random_transform


# main_pandar64: +X left, +Y back, +Z up
# benchmark FLU: +X forward, +Y left, +Z up
R_MAIN_PANDAR64_TO_FLU = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class BenchmarkPandaSetDataset(Dataset):
    """PandaSet benchmark dataset supporting same- and cross-frame modes."""

    def __init__(
        self,
        data_root: str = 'data/pandaset_processed',
        split: str = 'test',
        frame_mode: str = 'same',
        max_frame_gap: int = 40,
        max_dist: float = 10.0,
        seed: int = 2024,
    ):
        self.data_root = os.path.join(data_root, split)
        self.frame_mode = frame_mode
        if frame_mode not in ('same', 'cross'):
            raise ValueError(f"Unknown PandaSet frame_mode={frame_mode!r}")
        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(
                f'PandaSet data directory not found: {self.data_root}'
            )

        self.sequences = sorted(
            sequence
            for sequence in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, sequence))
        )
        self._n_frames = {}
        for sequence in self.sequences:
            pc_dir = os.path.join(self.data_root, sequence, 'pc')
            self._n_frames[sequence] = (
                len([name for name in os.listdir(pc_dir) if name.endswith('.npy')])
                if os.path.isdir(pc_dir)
                else 0
            )
        self.sequences = [
            sequence for sequence in self.sequences
            if self._n_frames[sequence] > 0
        ]

        if frame_mode == 'same':
            self.samples = [
                (sequence, frame_idx)
                for sequence in self.sequences
                for frame_idx in range(self._n_frames[sequence])
            ]
        else:
            self.samples = self._build_random_cross_index(
                max_frame_gap=max_frame_gap,
                max_dist=max_dist,
                seed=seed,
            )

        print(
            f'[BenchmarkPandaSet] {len(self.samples)} samples '
            f'(sequences={len(self.sequences)}, split={split}, mode={frame_mode}, '
            f'sampling=random_one, seed={seed}, max_frame_gap={max_frame_gap})'
        )

    def _load_pose_cache(self, sequence):
        cache = {}
        cam_dir = os.path.join(self.data_root, sequence, 'cam')
        for frame_idx in range(self._n_frames[sequence]):
            path = os.path.join(cam_dir, f'{frame_idx:06d}.npz')
            if os.path.isfile(path):
                with np.load(path) as data:
                    cache[frame_idx] = data['cam2world'].astype(np.float64)
        return cache

    def _build_random_cross_index(self, max_frame_gap, max_dist, seed):
        rng = random.Random(seed)
        samples = []
        for sequence in self.sequences:
            poses = self._load_pose_cache(sequence)
            n_frames = self._n_frames[sequence]
            for frame_i in range(n_frames):
                if frame_i not in poses:
                    continue
                candidates = []
                for frame_j in range(
                    max(0, frame_i - max_frame_gap),
                    min(n_frames, frame_i + max_frame_gap + 1),
                ):
                    if frame_j == frame_i or frame_j not in poses:
                        continue
                    distance = np.linalg.norm(
                        poses[frame_j][:3, 3] - poses[frame_i][:3, 3]
                    )
                    if distance <= max_dist:
                        candidates.append(frame_j)
                if candidates:
                    rng.shuffle(candidates)
                    samples.append((sequence, frame_i, candidates[0]))
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_frame(self, sequence, frame_idx):
        name = f'{frame_idx:06d}'
        base = os.path.join(self.data_root, sequence)

        raw = np.load(os.path.join(base, 'pc', f'{name}.npy')).astype(np.float32)
        if raw.shape[0] in (3, 4) and raw.shape[0] < raw.shape[1]:
            raw = raw.T
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError(
                f'Expected PandaSet pc shape (N, >=3), got {raw.shape}: '
                f'{sequence}/{name}'
            )
        pc_raw = raw[:, :3]

        int_norm_path = os.path.join(
            base, 'intensity_normals', f'{name}.npy'
        )
        int_norm = np.load(int_norm_path).astype(np.float32)
        if int_norm.shape[0] == 4 and int_norm.shape[0] < int_norm.shape[1]:
            int_norm = int_norm.T
        if int_norm.ndim != 2 or int_norm.shape[1] != 4:
            raise ValueError(
                f'Expected intensity_normals shape (N, 4), got '
                f'{int_norm.shape}: {int_norm_path}'
            )
        if len(int_norm) != len(pc_raw):
            raise ValueError(
                f'PandaSet point/normal count mismatch: pc={len(pc_raw)}, '
                f'intensity_normals={len(int_norm)}: {sequence}/{name}'
            )

        intensity = int_norm[:, 0].astype(np.float32)
        pc = (
            pc_raw.astype(np.float64) @ R_MAIN_PANDAR64_TO_FLU.T
        ).astype(np.float32)
        normals = (
            int_norm[:, 1:4].astype(np.float64)
            @ R_MAIN_PANDAR64_TO_FLU.T
        ).astype(np.float32)

        img_path = os.path.join(base, 'img', f'{name}.png')
        depth_path = os.path.join(base, 'depth', f'{name}.npy')
        with np.load(os.path.join(base, 'cam', f'{name}.npz')) as cam:
            intrinsics = cam['intrinsics'].astype(np.float64)
            lidar2cam_raw = cam['lidar2cam'].astype(np.float64)
            cam2world = cam['cam2world'].astype(np.float64)

        raw_from_flu = np.eye(4, dtype=np.float64)
        raw_from_flu[:3, :3] = R_MAIN_PANDAR64_TO_FLU.T
        lidar2cam = lidar2cam_raw @ raw_from_flu

        return (
            pc,
            intensity,
            normals,
            img_path,
            depth_path,
            intrinsics,
            lidar2cam,
            cam2world,
        )

    def __getitem__(self, idx):
        if self.frame_mode == 'same':
            return self._getitem_same(idx)
        return self._getitem_cross(idx)

    def _getitem_same(self, idx):
        sequence, frame_i = self.samples[idx]
        (
            pc,
            intensity,
            normals,
            img_path,
            depth_path,
            intrinsics,
            lidar2cam,
            _,
        ) = self._load_frame(sequence, frame_i)

        pc_cam = (
            pc @ lidar2cam[:3, :3].T + lidar2cam[:3, 3]
        ).astype(np.float32)
        normals_cam = (normals @ lidar2cam[:3, :3].T).astype(np.float32)
        perturbation, gt_pose = generate_random_transform()

        return dict(
            pc=pc,
            pc_cam=pc_cam,
            intensity=intensity,
            normals=normals,
            normals_cam=normals_cam,
            img_path=img_path,
            depth_path=depth_path,
            K=intrinsics,
            lidar2cam=lidar2cam,
            P_random=perturbation,
            gt_pose=gt_pose,
            frame_mode='same',
            dataset='PandaSet',
            axis_aligned=True,
            label=f'{sequence}_{frame_i:06d}',
        )

    def _getitem_cross(self, idx):
        sequence, frame_i, frame_j = self.samples[idx]
        (
            pc,
            intensity,
            normals,
            _,
            _,
            _,
            lidar2cam_i,
            cam2world_i,
        ) = self._load_frame(sequence, frame_i)
        (
            _,
            _,
            _,
            img_path,
            depth_path,
            intrinsics_j,
            _,
            cam2world_j,
        ) = self._load_frame(sequence, frame_j)

        pc_cam = (
            pc @ lidar2cam_i[:3, :3].T + lidar2cam_i[:3, 3]
        ).astype(np.float32)
        normals_cam = (normals @ lidar2cam_i[:3, :3].T).astype(np.float32)
        world2cam_j = np.linalg.inv(cam2world_j)
        lidar2cam_cross = world2cam_j @ cam2world_i @ lidar2cam_i
        gt_pose = world2cam_j @ cam2world_i

        return dict(
            pc=pc,
            pc_cam=pc_cam,
            intensity=intensity,
            normals=normals,
            normals_cam=normals_cam,
            img_path=img_path,
            depth_path=depth_path,
            K=intrinsics_j,
            lidar2cam=lidar2cam_cross.astype(np.float64),
            gt_pose=gt_pose.astype(np.float64),
            frame_mode='cross',
            dataset='PandaSet',
            axis_aligned=True,
            label=f'{sequence}_{frame_i:06d}_to_{frame_j:06d}',
        )
