#!/usr/bin/env python3
"""Prepare KITTI-360 drives 0009 and 0010 for ZIL evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import tempfile

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np
from PIL import Image
from kitti360scripts.helpers import curlVelodyneData


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = Path(__file__).resolve().parent / 'raw'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'kitti360_processed'
TEST_SEQUENCES = (
    '2013_05_28_drive_0009_sync',
    '2013_05_28_drive_0010_sync',
)
CHUNK_SIZE = 200


def rodrigues(matrix):
    """Convert a rotation matrix to the axis-angle vector used by the devkit."""
    axis = np.asarray([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ], dtype=np.float64)
    magnitude = np.hypot(axis[0], np.hypot(axis[1], axis[2]))
    theta = np.arctan2(magnitude, np.trace(matrix) - 1)
    if magnitude == 0:
        return np.zeros(3, dtype=np.float64)
    return axis / magnitude * theta


def atomic_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, value)
    temporary.replace(path)


def atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
        np.savez(handle, **values)
    temporary.replace(path)


def atomic_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.jpg', delete=False) as handle:
        temporary = Path(handle.name)
    Image.fromarray(image).save(temporary, quality=80)
    temporary.replace(path)


def atomic_exr(path, depth):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.exr', delete=False) as handle:
        temporary = Path(handle.name)
    if not cv2.imwrite(str(temporary), depth):
        temporary.unlink(missing_ok=True)
        raise OSError(f'Failed to write OpenEXR depth map: {path}')
    temporary.replace(path)


def read_variable(handle, name, rows, columns):
    handle.seek(0)
    for line in handle:
        if line.startswith(name + ':'):
            values = line.split(':', 1)[1].strip().split()
            if len(values) != rows * columns:
                raise ValueError(f'Invalid {name} in {handle.name}')
            return np.asarray([float(value) for value in values]).reshape(rows, columns)
    return None


def load_calibration(root):
    root = Path(root)
    calibration_root = root / 'calibration'
    last_row = np.asarray([[0, 0, 0, 1]], dtype=np.float64)
    cam0_to_velo = np.concatenate((
        np.loadtxt(calibration_root / 'calib_cam_to_velo.txt').reshape(3, 4), last_row))
    velo_to_cam0 = np.linalg.inv(cam0_to_velo)

    perspective = {}
    with (calibration_root / 'perspective.txt').open() as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            key = parts[0].rstrip(':')
            if key in {'P_rect_00', 'P_rect_01'}:
                perspective[key] = np.asarray([float(value) for value in parts[1:]]).reshape(3, 4)
            elif key in {'R_rect_00', 'R_rect_01'}:
                matrix = np.eye(4)
                matrix[:3, :3] = np.asarray([float(value) for value in parts[1:]]).reshape(3, 3)
                perspective[key] = matrix
            elif key in {'S_rect_00', 'S_rect_01'}:
                perspective[key] = tuple(int(float(value)) for value in parts[1:3])
    required = {'P_rect_00', 'P_rect_01', 'R_rect_00', 'R_rect_01',
                'S_rect_00', 'S_rect_01'}
    missing = required - perspective.keys()
    if missing:
        raise ValueError(f'Missing KITTI-360 calibration values: {sorted(missing)}')
    intrinsics0 = perspective['P_rect_00'][:3, :3].copy()
    intrinsics1 = perspective['P_rect_01'][:3, :3].copy()
    cam1_from_cam0 = np.eye(4)
    cam1_from_cam0[:3, 3] = (
        np.linalg.inv(intrinsics1) @ perspective['P_rect_01'][:, 3])

    with (calibration_root / 'calib_cam_to_pose.txt').open() as handle:
        cam0_to_pose = read_variable(handle, 'image_00', 3, 4)
    if cam0_to_pose is None:
        raise ValueError('Missing image_00 in KITTI-360 calib_cam_to_pose.txt')
    cam0_to_pose = np.concatenate((cam0_to_pose, last_row))
    velo_to_pose = cam0_to_pose @ velo_to_cam0
    velo_to_rect0 = perspective['R_rect_00'] @ velo_to_cam0
    return {
        'K_00': intrinsics0,
        'K_01': intrinsics1,
        'velo_to_rect0': velo_to_rect0,
        'velo_to_rect1': cam1_from_cam0 @ velo_to_rect0,
        'T_cam1_from_cam0': cam1_from_cam0,
        'TrVeloToPose': velo_to_pose,
    }


def load_poses(root, sequence, filename, rows):
    path = Path(root) / 'data_poses' / sequence / filename
    if not path.is_file():
        raise FileNotFoundError(f'Missing KITTI-360 poses: {path}')
    data = np.atleast_2d(np.loadtxt(path))
    frame_ids = data[:, 0].astype(int)
    matrices = data[:, 1:].reshape(-1, rows, 4)
    result = {}
    for frame_id, matrix in zip(frame_ids, matrices):
        if rows == 3:
            matrix = np.concatenate((matrix, np.asarray([[0., 0., 0., 1.]])))
        result[int(frame_id)] = matrix
    return result


def curl_point_cloud(path, frame_id, imu_poses, velo_to_pose):
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4).astype(np.float64)
    relative_pose = np.eye(4)
    if frame_id in imu_poses:
        if frame_id == 1 and frame_id + 1 in imu_poses:
            relative_pose = np.linalg.inv(imu_poses[frame_id + 1]) @ imu_poses[frame_id]
        elif frame_id != 1 and frame_id - 1 in imu_poses:
            relative_pose = np.linalg.inv(imu_poses[frame_id]) @ imu_poses[frame_id - 1]
    delta = np.linalg.inv(velo_to_pose) @ relative_pose @ velo_to_pose
    rotation = rodrigues(delta[:3, :3]).flatten()
    curled = curlVelodyneData.cCurlVelodyneData(
        points, np.copy(points), rotation, delta[:3, 3])
    return curled.astype(np.float32)


def valid_frames(root, sequence, poses):
    root = Path(root)
    lidar_root = root / 'data_3d_raw' / sequence / 'velodyne_points' / 'data'
    image_roots = [
        root / 'data_2d_raw' / sequence / 'image_00' / 'data_rect',
        root / 'data_2d_raw' / sequence / 'image_01' / 'data_rect',
    ]
    for path in (lidar_root, *image_roots):
        if not path.is_dir():
            raise FileNotFoundError(f'Missing KITTI-360 directory: {path}')
    lidar = {int(path.stem) for path in lidar_root.glob('*.bin')}
    images = [{int(path.stem) for path in image_root.glob('*.png')}
              for image_root in image_roots]
    return sorted(lidar & images[0] & images[1] & poses.keys()), lidar_root, image_roots


def frame_paths(output_root, sequence, sequence_index):
    chunk_index, local_index = divmod(sequence_index, CHUNK_SIZE)
    chunk_root = Path(output_root) / 'test' / f'{sequence}_{chunk_index:03d}'
    name = f'{local_index:05d}'
    paths = {'pc': chunk_root / f'{name}.npy'}
    for camera in range(2):
        paths[f'image_{camera}'] = chunk_root / f'{name}_{camera}.jpg'
        paths[f'depth_{camera}'] = chunk_root / f'{name}_{camera}.exr'
        paths[f'cam_{camera}'] = chunk_root / f'{name}_{camera}.npz'
    return chunk_root, paths


def valid_products(paths):
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        points = np.load(paths['pc'], mmap_mode='r')
        if points.ndim != 2 or points.shape[1] != 4 or points.dtype != np.float32:
            return False
        for camera in range(2):
            with Image.open(paths[f'image_{camera}']) as image:
                width, height = image.size
            depth = cv2.imread(str(paths[f'depth_{camera}']), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.shape != (height, width) or depth.dtype != np.float32:
                return False
            with np.load(paths[f'cam_{camera}']) as values:
                if (values['intrinsics'].shape != (3, 3) or
                        values['lidar2cam'].shape != (4, 4) or
                        values['cam2world'].shape != (4, 4)):
                    return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def process_sequence(raw_root, output_root, sequence, max_frames, repair):
    raw_root, output_root = Path(raw_root).resolve(), Path(output_root)
    calibration = load_calibration(raw_root)
    poses = load_poses(raw_root, sequence, 'cam0_to_world.txt', 4)
    imu_poses = load_poses(raw_root, sequence, 'poses.txt', 3)
    frames, lidar_root, image_roots = valid_frames(raw_root, sequence, poses)
    selected = frames[:max_frames] if max_frames else frames
    intrinsics = [calibration['K_00'], calibration['K_01']]
    lidar2cam = [calibration['velo_to_rect0'], calibration['velo_to_rect1']]
    cam0_from_cam1 = np.linalg.inv(calibration['T_cam1_from_cam0'])
    reused = written = 0
    mappings = {}

    for sequence_index, frame_id in enumerate(selected):
        chunk_root, paths = frame_paths(output_root, sequence, sequence_index)
        mappings.setdefault(chunk_root, []).append(frame_id)
        if valid_products(paths):
            reused += 1
            continue
        if any(path.exists() for path in paths.values()) and not repair:
            raise ValueError(
                f'Incomplete or invalid KITTI-360 frame; rerun with --repair: {frame_id:010d}')
        points = curl_point_cloud(
            lidar_root / f'{frame_id:010d}.bin', frame_id, imu_poses,
            calibration['TrVeloToPose'])[:, :4]
        atomic_npy(paths['pc'], points.astype(np.float32))
        cam0_to_world = poses[frame_id]
        cam2world = [cam0_to_world, cam0_to_world @ cam0_from_cam1]
        homogeneous = np.concatenate(
            (points[:, :3], np.ones((len(points), 1), dtype=np.float32)), axis=1,
        ).astype(np.float64)
        for camera in range(2):
            source_image = image_roots[camera] / f'{frame_id:010d}.png'
            bgr = cv2.imread(str(source_image))
            if bgr is None:
                raise OSError(f'Cannot read KITTI-360 image: {source_image}')
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            camera_points = (lidar2cam[camera] @ homogeneous.T).T[:, :3]
            camera_points = camera_points[camera_points[:, 2] > 0]
            projected = (intrinsics[camera] @ camera_points.T).T
            valid = projected[:, 2] > 1e-3
            projected, camera_points = projected[valid], camera_points[valid]
            u = np.round(projected[:, 0] / projected[:, 2]).astype(np.int32)
            v = np.round(projected[:, 1] / projected[:, 2]).astype(np.int32)
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            u, v = u[inside], v[inside]
            depth = camera_points[inside, 2].astype(np.float32)
            order = np.argsort(depth)[::-1]
            depth_map = np.zeros((height, width), dtype=np.float32)
            depth_map[v[order], u[order]] = depth[order]
            atomic_image(paths[f'image_{camera}'], image)
            atomic_exr(paths[f'depth_{camera}'], depth_map)
            atomic_npz(
                paths[f'cam_{camera}'],
                intrinsics=intrinsics[camera].astype(np.float32),
                cam2world=cam2world[camera].astype(np.float32),
                lidar2cam=lidar2cam[camera].astype(np.float32),
            )
        if not valid_products(paths):
            raise ValueError(
                f'KITTI-360 frame failed validation after writing: '
                f'{sequence}/{frame_id}'
            )
        written += 1
        if (sequence_index + 1) % 100 == 0 or sequence_index + 1 == len(selected):
            print(f'[KITTI-360 {sequence}] {sequence_index + 1}/{len(selected)}', flush=True)

    for chunk_root, frame_ids in mappings.items():
        mapping_path = chunk_root / 'frame_mapping.npy'
        expected = np.asarray(frame_ids)
        if mapping_path.is_file() and not repair:
            current = np.load(mapping_path)
            if not np.array_equal(current, expected):
                raise ValueError(f'Invalid frame mapping; rerun with --repair: {mapping_path}')
        else:
            atomic_npy(mapping_path, expected)
            current = np.load(mapping_path)
            if not np.array_equal(current, expected):
                raise ValueError(f'Invalid frame mapping after writing: {mapping_path}')
    return sequence, len(selected), written, reused


def verify(raw_root, output_root, max_frames=0):
    raw_root, output_root = Path(raw_root).resolve(), Path(output_root)
    checked = 0
    for sequence in TEST_SEQUENCES:
        poses = load_poses(raw_root, sequence, 'cam0_to_world.txt', 4)
        frames, _, _ = valid_frames(raw_root, sequence, poses)
        selected = frames[:max_frames] if max_frames else frames
        for sequence_index, frame_id in enumerate(selected):
            chunk_root, paths = frame_paths(output_root, sequence, sequence_index)
            if not valid_products(paths):
                raise ValueError(f'Invalid processed KITTI-360 frame: {sequence}/{frame_id}')
            mapping = np.load(chunk_root / 'frame_mapping.npy')
            local_index = sequence_index % CHUNK_SIZE
            if int(mapping[local_index]) != frame_id:
                raise ValueError(f'KITTI-360 frame mapping mismatch: {chunk_root}')
            checked += 1
            sequence_checked = sequence_index + 1
            if sequence_checked % 500 == 0 or sequence_checked == len(selected):
                print(
                    f'[KITTI-360 verify {sequence}] '
                    f'{sequence_checked}/{len(selected)}',
                    flush=True,
                )
    print(f'KITTI-360 verification passed: {checked} frames across drives 0009 and 0010.')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('preprocess', 'verify'))
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-frames-per-sequence', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--repair', action='store_true')
    return parser.parse_args()


def run_job(arguments):
    return process_sequence(*arguments)


def main():
    args = parse_args()
    if args.workers < 1 or args.max_frames_per_sequence < 0:
        raise ValueError('workers must be positive and max frames cannot be negative')
    if args.command == 'verify':
        verify(args.raw_root, args.output_root, args.max_frames_per_sequence)
        return
    jobs = [(args.raw_root, args.output_root, sequence,
             args.max_frames_per_sequence, args.repair)
            for sequence in TEST_SEQUENCES]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
        results = list(executor.map(run_job, jobs))
    for sequence, total, written, reused in results:
        print(f'[KITTI-360 {sequence}] complete: total={total}, written={written}, reused={reused}')
    checked = sum(total for _, total, _, _ in results)
    print(f'KITTI-360 verification passed: {checked} frames across drives 0009 and 0010.')


if __name__ == '__main__':
    main()
