#!/usr/bin/env python3
"""Prepare KITTI odometry sequences 09 and 10 for ZIL evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = Path(__file__).resolve().parent / 'raw'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'KITTI_processed' / 'dataset'
TEST_SEQUENCES = (9, 10)
CHUNK_SIZE = 200
CAMERAS = ('2', '3')


def atomic_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, value)
    temporary.replace(path)


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def dataset_root(raw_root):
    raw_root = Path(raw_root).resolve()
    candidate = raw_root / 'dataset'
    return candidate if candidate.is_dir() else raw_root


def parse_calibration(path):
    values = {}
    with Path(path).open() as handle:
        for line in handle:
            key, payload = line.split(':', 1)
            matrix = np.fromstring(payload, sep=' ').reshape(3, 4).astype(np.float32)
            if key == 'Tr':
                transform = np.identity(4)
                transform[:3] = matrix
                values[key] = transform
                continue
            intrinsics = matrix[:3, :3]
            values[f'{key}_K'] = intrinsics
            fx, fy = intrinsics[0, 0], intrinsics[1, 1]
            cx, cy = intrinsics[0, 2], intrinsics[1, 2]
            tz = matrix[2, 3]
            transform = np.identity(4)
            transform[:3, 3] = (
                (matrix[0, 3] - cx * tz) / fx,
                (matrix[1, 3] - cy * tz) / fy,
                tz,
            )
            values[key] = transform
    required = {'Tr', 'P2', 'P2_K', 'P3', 'P3_K'}
    missing = required - values.keys()
    if missing:
        raise ValueError(f'Missing KITTI calibration entries {sorted(missing)} in {path}')
    return values


def raw_frame_names(root, sequence):
    sequence_root = root / 'sequences' / f'{sequence:02d}'
    groups = []
    for subdir, suffix in [('velodyne', '.bin'), ('image_2', '.png'), ('image_3', '.png')]:
        path = sequence_root / subdir
        if not path.is_dir():
            raise FileNotFoundError(f'Missing KITTI directory: {path}')
        groups.append({item.stem for item in path.glob(f'*{suffix}')})
    if not all(group == groups[0] for group in groups[1:]):
        raise ValueError(f'KITTI sequence {sequence:02d} has mismatched LiDAR/image frames')
    return sorted(groups[0])


def prepare_metadata(root, output_root, sequence, repair=False):
    source_calib = root / 'calib' / f'{sequence:02d}' / 'calib.txt'
    source_times = root / 'calib' / f'{sequence:02d}' / 'times.txt'
    if not source_calib.is_file():
        source_calib = root / 'sequences' / f'{sequence:02d}' / 'calib.txt'
    if not source_times.is_file():
        source_times = root / 'sequences' / f'{sequence:02d}' / 'times.txt'
    for source in (source_calib, source_times):
        if not source.is_file():
            raise FileNotFoundError(f'Missing KITTI metadata: {source}')
    metadata_root = output_root / 'calib' / f'{sequence:02d}'
    for source in (source_calib, source_times):
        destination = metadata_root / source.name
        if repair or not destination.is_file() or source.read_bytes() != destination.read_bytes():
            atomic_copy(source, destination)

    pose_file = root / 'poses' / f'{sequence:02d}.txt'
    if not pose_file.is_file():
        raise FileNotFoundError(f'Missing KITTI poses: {pose_file}')
    poses = np.loadtxt(pose_file).reshape(-1, 3, 4)
    pose_root = output_root / 'poses' / f'{sequence:02d}'
    for index, pose in enumerate(poses):
        destination = pose_root / f'{index:06d}.npy'
        matrix = np.eye(4, dtype=pose.dtype)
        matrix[:3] = pose
        if destination.is_file() and not repair:
            saved = np.load(destination, mmap_mode='r')
            if saved.shape == (4, 4) and np.array_equal(saved, matrix):
                continue
            raise ValueError(f'Invalid existing KITTI pose; rerun with --repair: {destination}')
        atomic_npy(destination, matrix)
    return parse_calibration(source_calib), len(poses)


def output_paths(output_root, sequence, name):
    chunk = int(name) // CHUNK_SIZE
    root = output_root / 'sequences' / f'{sequence:02d}_{chunk:02d}'
    return {
        'lidar': root / 'lidar' / f'{name}.npy',
        'image_2': root / 'image_2' / f'{name}.png',
        'image_3': root / 'image_3' / f'{name}.png',
        'depth_2': root / 'depth_2' / f'{name}.npy',
        'depth_3': root / 'depth_3' / f'{name}.npy',
    }


def valid_products(paths):
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        pc = np.load(paths['lidar'], mmap_mode='r')
        if pc.ndim != 2 or pc.shape[1] != 4 or pc.dtype != np.float32:
            return False
        for camera in CAMERAS:
            with Image.open(paths[f'image_{camera}']) as image:
                width, height = image.size
            depth = np.load(paths[f'depth_{camera}'], mmap_mode='r')
            if depth.shape != (height, width) or depth.dtype != np.float32:
                return False
    except (OSError, ValueError):
        return False
    return True


def depth_map(points, image_size, intrinsics, lidar2cam):
    homogeneous = np.concatenate(
        (points[:, :3], np.ones((len(points), 1), dtype=np.float32)), axis=1)
    camera_points = np.einsum('ij,nj->ni', lidar2cam, homogeneous)
    camera_points = camera_points[camera_points[:, 2] > 0]
    projected = np.einsum('ij,nj->ni', intrinsics, camera_points[:, :3])
    valid = projected[:, 2] > 1e-3
    projected, camera_points = projected[valid], camera_points[valid]
    projected[:, 0] /= projected[:, 2]
    projected[:, 1] /= projected[:, 2]
    finite = np.isfinite(projected[:, 0]) & np.isfinite(projected[:, 1])
    projected, camera_points = projected[finite], camera_points[finite]
    u = projected[:, 0].astype(np.int32)
    v = projected[:, 1].astype(np.int32)
    width, height = image_size
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, depth = u[inside], v[inside], camera_points[inside, 2]
    order = np.argsort(depth)[::-1]
    result = np.zeros((height, width), dtype=np.float32)
    result[v[order], u[order]] = depth[order]
    return result


def process_sequence(raw_root, output_root, sequence, max_frames, repair):
    root = dataset_root(raw_root)
    output_root = Path(output_root)
    calibration, pose_count = prepare_metadata(root, output_root, sequence, repair)
    names = raw_frame_names(root, sequence)
    if len(names) != pose_count:
        raise ValueError(
            f'KITTI sequence {sequence:02d}: {len(names)} frames but {pose_count} poses')
    selected = names[:max_frames] if max_frames else names
    reused = written = 0
    sequence_root = root / 'sequences' / f'{sequence:02d}'
    for position, name in enumerate(selected, 1):
        paths = output_paths(output_root, sequence, name)
        if valid_products(paths):
            reused += 1
            continue
        if any(path.exists() for path in paths.values()) and not repair:
            raise ValueError(f'Incomplete or invalid KITTI frame; rerun with --repair: {name}')
        points = np.fromfile(sequence_root / 'velodyne' / f'{name}.bin', dtype=np.float32)
        if points.size % 4:
            raise ValueError(f'Invalid KITTI point cloud: {name}.bin')
        points = points.reshape(-1, 4)
        atomic_npy(paths['lidar'], points.astype(np.float32))
        for camera in CAMERAS:
            source_image = sequence_root / f'image_{camera}' / f'{name}.png'
            with Image.open(source_image) as image:
                size = image.size
            lidar2cam = calibration[f'P{camera}'] @ calibration['Tr']
            atomic_npy(
                paths[f'depth_{camera}'],
                depth_map(points, size, calibration[f'P{camera}_K'], lidar2cam),
            )
            atomic_copy(source_image, paths[f'image_{camera}'])
        written += 1
        if position % 100 == 0 or position == len(selected):
            print(f'[KITTI {sequence:02d}] {position}/{len(selected)}', flush=True)
    return sequence, len(selected), written, reused


def verify(raw_root, output_root, max_frames=0):
    root, output_root = dataset_root(raw_root), Path(output_root)
    checked = 0
    for sequence in TEST_SEQUENCES:
        names = raw_frame_names(root, sequence)
        selected = names[:max_frames] if max_frames else names
        calibration = output_root / 'calib' / f'{sequence:02d}' / 'calib.txt'
        if not calibration.is_file():
            raise FileNotFoundError(f'Missing processed KITTI calibration: {calibration}')
        for name in selected:
            if not valid_products(output_paths(output_root, sequence, name)):
                raise ValueError(f'Invalid processed KITTI frame {sequence:02d}/{name}')
            pose = output_root / 'poses' / f'{sequence:02d}' / f'{name}.npy'
            if not pose.is_file() or np.load(pose, mmap_mode='r').shape != (4, 4):
                raise ValueError(f'Invalid processed KITTI pose: {pose}')
            checked += 1
    print(f'KITTI verification passed: {checked} frames across sequences 09 and 10.')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('preprocess', 'verify'))
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-frames-per-sequence', type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument('--repair', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.workers < 1 or args.max_frames_per_sequence < 0:
        raise ValueError('workers must be positive and max frames must be non-negative')
    if args.command == 'verify':
        verify(args.raw_root, args.output_root, args.max_frames_per_sequence)
        return
    jobs = [(args.raw_root, args.output_root, sequence,
             args.max_frames_per_sequence, args.repair) for sequence in TEST_SEQUENCES]
    if args.workers == 1:
        results = [process_sequence(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
            results = list(executor.map(lambda_args, jobs))
    for sequence, total, written, reused in results:
        print(f'[KITTI {sequence:02d}] complete: total={total}, written={written}, reused={reused}')
    verify(args.raw_root, args.output_root, args.max_frames_per_sequence)


def lambda_args(arguments):
    return process_sequence(*arguments)


if __name__ == '__main__':
    main()
