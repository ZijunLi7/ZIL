#!/usr/bin/env python3
"""Prepare the nuScenes v1.0-test evaluation split for ZIL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
import tempfile

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from PIL import Image
from pyquaternion import Quaternion


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = Path(__file__).resolve().parent / 'raw'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'nuscenes_processed'
TEST_VERSION = 'v1.0-test'
CAMERA = 'CAM_FRONT'
FRAME_SKIP = 2
MAX_TRANSLATION = 10.0
MIN_VISIBLE_POINTS = 600
NIGHT_SCENES = {
    'e59a4d0cc6a84ed59f78fb21a45cdcb4', '7209495d06f24712a063ac6c4a9b403b',
    '3d776ea805f240bb925bd9b50b258416', '48f81c548d0148fc8010a73d70b2ef9c',
    '2ab683f384234dce89800049dec19a30', '7edca4c44eac4f52a3105e1794e56b7e',
    '81c939ce8c0d4cc7b159cb5ed4c4e712', '24e6e64ecf794be4a51f7454c8b6d0b2',
    '828ed34a5e0c456fbf0751cabbab3341', 'edfd6cfd1805477fbeadbd29f39ed599',
    '7692a3e112b44b408d191e45954a813c', '58d27a9f83294d99a4ff451dcad5f4d2',
    'a1573aef0bf74324b373dd8a22b4dd68', 'ba06095d4e2e425b8e398668abc301d8',
    '7c315a1db2ac49439d281605f3cca6be', '732d7a84353f4ada803a9a115728496c',
    '1630a1d9cf8a46b3843662a23126e3f6', 'f437809584344859882bdff7f8784c43',
}
PRODUCTS = {'pc': '.npy', 'img': '.png', 'depth': '.npy', 'cam': '.npz'}
_CONTEXT = {}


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


def atomic_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.png', delete=False) as handle:
        temporary = Path(handle.name)
    Image.fromarray(image).save(temporary, format='PNG')
    temporary.replace(path)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write('\n')
    temporary.replace(path)


def rigid_inverse(matrix):
    result = np.zeros((matrix.shape[0], 4), dtype=matrix.dtype)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    if matrix.shape[0] == 4:
        result[3, 3] = 1
    return result


def transform(rotation, translation):
    result = np.identity(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def sample_pose(nusc, sample_data):
    pose = nusc.get('ego_pose', sample_data['ego_pose_token'])
    rotation = np.asarray(Quaternion(pose['rotation']).rotation_matrix).astype(np.float32)
    translation = np.asarray(pose['translation']).astype(np.float32)
    return transform(rotation, translation)


def calibration(nusc, sample_data):
    value = nusc.get('calibrated_sensor', sample_data['calibrated_sensor_token'])
    rotation = np.asarray(Quaternion(value['rotation']).rotation_matrix).astype(np.float32)
    translation = np.asarray(value['translation']).astype(np.float32)
    return transform(rotation, translation)


def scene_lidar_tokens(nusc, scene_token):
    scene = nusc.get('scene', scene_token)
    sample = nusc.get('sample', scene['first_sample_token'])
    lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    tokens = [lidar['token']]
    counter = 1
    while lidar['next']:
        lidar = nusc.get('sample_data', lidar['next'])
        counter += 1
        if counter % FRAME_SKIP == 0:
            tokens.append(lidar['token'])
    return tokens


def nearby_direction(nusc, initial, direction, lidar_pose_inverse, tokens):
    if not initial[direction]:
        return
    camera = nusc.get('sample_data', initial[direction])
    while True:
        camera_token = camera[direction]
        if not camera_token:
            break
        camera = nusc.get('sample_data', camera_token)
        displacement = (lidar_pose_inverse @ sample_pose(nusc, camera))[:3, 3]
        if np.linalg.norm(displacement) >= MAX_TRANSLATION:
            break
        tokens.append(camera_token)


def nearby_front_cameras(nusc, lidar_token):
    lidar = nusc.get('sample_data', lidar_token)
    lidar_pose_inverse = rigid_inverse(sample_pose(nusc, lidar))
    sample = nusc.get('sample', lidar['sample_token'])
    initial_token = sample['data'][CAMERA]
    initial = nusc.get('sample_data', initial_token)
    tokens = [initial_token]
    nearby_direction(nusc, initial, 'next', lidar_pose_inverse, tokens)
    nearby_direction(nusc, initial, 'prev', lidar_pose_inverse, tokens)
    return tokens


def build_dataset_info(nusc):
    rows = []
    for scene in nusc.scene:
        if ('night' in scene['description'] or 'Night' in scene['description'] or
                scene['token'] in NIGHT_SCENES):
            continue
        scene_tokens = scene_lidar_tokens(nusc, scene['token'])
        for lidar_token in scene_tokens:
            rows.append((lidar_token, {CAMERA: nearby_front_cameras(nusc, lidar_token)}))
        print(
            f'[nuScenes metadata] {scene["name"]}: '
            f'{len(scene_tokens)} selected LiDAR frames '
            f'({len(rows)} total so far)',
            flush=True,
        )
    return rows


def load_or_build_dataset_info(raw_test_root, output_root, rebuild=False):
    cache = Path(output_root) / 'dataset_info.list'
    if cache.is_file() and not rebuild:
        with cache.open('rb') as handle:
            return pickle.load(handle)
    nusc = NuScenes(version=TEST_VERSION, dataroot=str(raw_test_root), verbose=False)
    rows = build_dataset_info(nusc)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
        temporary = Path(handle.name)
        pickle.dump(rows, handle)
    temporary.replace(cache)
    return rows


def group_by_scene(nusc, rows):
    groups = {}
    for index, (lidar_token, cameras) in enumerate(rows):
        lidar = nusc.get('sample_data', lidar_token)
        sample = nusc.get('sample', lidar['sample_token'])
        groups.setdefault(sample['scene_token'], []).append((index, lidar_token, cameras[CAMERA]))
    return groups


def product_paths(scene_root, name):
    return {kind: scene_root / kind / f'{name}{suffix}' for kind, suffix in PRODUCTS.items()}


def valid_products(scene_root, record):
    if record.get('status') != 'saved':
        return record.get('status') == 'skipped'
    paths = product_paths(scene_root, record['name'])
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        pc = np.load(paths['pc'], mmap_mode='r')
        depth = np.load(paths['depth'], mmap_mode='r')
        with Image.open(paths['img']) as image:
            width, height = image.size
        with np.load(paths['cam']) as values:
            shapes = (values['intrinsics'].shape, values['lidar2cam'].shape,
                      values['cam2world'].shape)
        return (pc.ndim == 2 and pc.shape[1] == 4 and pc.dtype == np.float32 and
                depth.shape == (height, width) and depth.dtype == np.float32 and
                shapes == ((3, 3), (4, 4), (4, 4)))
    except (OSError, ValueError, KeyError):
        return False


def process_frame(nusc, lidar_token, camera_tokens):
    lidar = nusc.get('sample_data', lidar_token)
    cloud = LidarPointCloud.from_file(str(Path(nusc.dataroot) / lidar['filename']))
    points = cloud.points[:3, :]
    intensity = cloud.points[3:4, :]
    inside_ego = ((points[0] < 0.8) & (points[0] > -0.8) &
                  (points[1] < 2.7) & (points[1] > -2.7))
    points, intensity = points[:, ~inside_ego], intensity[:, ~inside_ego]
    points = points.astype(np.float32)
    intensity = intensity.astype(np.float32)
    lidar_calibration = calibration(nusc, lidar)
    lidar_pose = sample_pose(nusc, lidar)

    for camera_token in camera_tokens:
        camera = nusc.get('sample_data', camera_token)
        image = np.asarray(Image.open(Path(nusc.dataroot) / camera['filename']))
        camera_calibration_record = nusc.get(
            'calibrated_sensor', camera['calibrated_sensor_token'])
        intrinsics = np.asarray(
            camera_calibration_record['camera_intrinsic']).astype(np.float32)
        image = cv2.resize(
            image,
            (int(round(image.shape[1] * 0.5)), int(round(image.shape[0] * 0.5))),
            interpolation=cv2.INTER_LINEAR,
        )
        intrinsics = 0.5 * intrinsics
        intrinsics[2, 2] = 1
        camera_calibration = calibration(nusc, camera)
        camera_pose = sample_pose(nusc, camera)
        lidar2cam = np.dot(
            rigid_inverse(camera_calibration),
            np.dot(rigid_inverse(camera_pose), np.dot(lidar_pose, lidar_calibration)),
        )
        camera_points = lidar2cam[:3, :3] @ points + lidar2cam[:3, 3:]
        projected = intrinsics @ camera_points
        depth = projected[2]
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = projected[:2] / projected[2:]
        height, width = image.shape[:2]
        inside = ((depth > 0) & (uv[0] >= 0) & (uv[0] <= width - 1) &
                  (uv[1] >= 0) & (uv[1] <= height - 1))
        if np.sum(inside) <= MIN_VISIBLE_POINTS or not np.isfinite(camera_pose).all():
            continue
        valid = inside & np.isfinite(uv[0]) & np.isfinite(uv[1])
        u = uv[0, valid].astype(np.int32)
        v = uv[1, valid].astype(np.int32)
        valid_depth = depth[valid]
        order = np.argsort(valid_depth)[::-1]
        depth_map = np.zeros((height, width), dtype=np.float32)
        depth_map[v[order], u[order]] = valid_depth[order]
        return {
            'pc': np.concatenate((points.T, intensity.T), axis=1).astype(np.float32),
            'img': image,
            'depth': depth_map,
            'intrinsics': intrinsics,
            'lidar2cam': lidar2cam,
            'cam2world': camera_pose @ camera_calibration,
            'camera_token': camera_token,
        }
    return None


def initialize_worker(raw_test_root, output_root, repair):
    _CONTEXT['nusc'] = NuScenes(
        version=TEST_VERSION, dataroot=str(raw_test_root), verbose=False)
    _CONTEXT['output_root'] = Path(output_root)
    _CONTEXT['repair'] = repair


def process_scene(job):
    scene_token, rows = job
    nusc = _CONTEXT['nusc']
    scene_root = _CONTEXT['output_root'] / 'test' / scene_token
    records_root = scene_root / 'records'
    records_root.mkdir(parents=True, exist_ok=True)
    saved = skipped = reused = 0
    for local_index, (global_index, lidar_token, cameras) in enumerate(rows):
        record_path = records_root / f'{local_index:06d}.json'
        if record_path.is_file():
            with record_path.open() as handle:
                record = json.load(handle)
            if record.get('global_index') != global_index or record.get('lidar_token') != lidar_token:
                raise ValueError(f'nuScenes record/input mismatch: {record_path}')
            if valid_products(scene_root, record):
                if record['status'] == 'saved':
                    if record['name'] != f'{saved:06d}':
                        raise ValueError(f'Non-contiguous nuScenes output: {record_path}')
                    saved += 1
                else:
                    skipped += 1
                reused += 1
                continue
            if not _CONTEXT['repair']:
                raise ValueError(f'Invalid nuScenes output; rerun with --repair: {record_path}')

        product = process_frame(nusc, lidar_token, cameras)
        record = {'global_index': global_index, 'lidar_token': lidar_token}
        if product is None:
            record.update({'status': 'skipped', 'reason': 'no_valid_front_camera'})
            skipped += 1
        else:
            name = f'{saved:06d}'
            paths = product_paths(scene_root, name)
            atomic_npy(paths['pc'], product['pc'])
            atomic_png(paths['img'], product['img'])
            atomic_npy(paths['depth'], product['depth'])
            atomic_npz(paths['cam'], intrinsics=product['intrinsics'],
                       lidar2cam=product['lidar2cam'], cam2world=product['cam2world'])
            record.update({'status': 'saved', 'name': name,
                           'camera_token': product['camera_token']})
            saved += 1
        atomic_json(record_path, record)
    print(f'[nuScenes {scene_token}] inputs={len(rows)} saved={saved} '
          f'skipped={skipped} reused={reused}', flush=True)
    return scene_token, len(rows), saved, skipped, reused


def verify_groups(output_root, groups):
    output_root = Path(output_root)
    saved_total = input_total = 0
    for scene_token, rows in groups.items():
        scene_root = output_root / 'test' / scene_token
        saved = 0
        for local_index, (global_index, lidar_token, _) in enumerate(rows):
            record_path = scene_root / 'records' / f'{local_index:06d}.json'
            if not record_path.is_file():
                raise FileNotFoundError(f'Missing nuScenes record: {record_path}')
            with record_path.open() as handle:
                record = json.load(handle)
            if record.get('global_index') != global_index or record.get('lidar_token') != lidar_token:
                raise ValueError(f'nuScenes record/input mismatch: {record_path}')
            if not valid_products(scene_root, record):
                raise ValueError(f'Invalid processed nuScenes record: {record_path}')
            if record['status'] == 'saved':
                if record['name'] != f'{saved:06d}':
                    raise ValueError(f'Non-contiguous nuScenes output: {record_path}')
                saved += 1
        for kind, suffix in PRODUCTS.items():
            actual = {path.stem for path in (scene_root / kind).glob(f'*{suffix}')}
            expected = {f'{index:06d}' for index in range(saved)}
            if actual != expected:
                raise ValueError(f'Unexpected files in {scene_root / kind}')
        saved_total += saved
        input_total += len(rows)
    print(f'nuScenes verification passed: {saved_total} samples from '
          f'{input_total} LiDAR frames across {len(groups)} daytime test scenes.')


def prepare_groups(raw_root, output_root, rebuild_info, max_scenes, max_lidars):
    raw_root = Path(raw_root).resolve()
    raw_test_root = raw_root / 'test' if (raw_root / 'test').is_dir() else raw_root
    metadata = raw_test_root / TEST_VERSION / 'scene.json'
    if not metadata.is_file():
        raise FileNotFoundError(f'Missing nuScenes test metadata: {metadata}')
    rows = load_or_build_dataset_info(raw_test_root, output_root, rebuild_info)
    nusc = NuScenes(version=TEST_VERSION, dataroot=str(raw_test_root), verbose=False)
    groups = group_by_scene(nusc, rows)
    if max_scenes:
        groups = dict(list(groups.items())[:max_scenes])
    if max_lidars:
        groups = {scene: values[:max_lidars] for scene, values in groups.items()}
    return raw_test_root, groups


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('preprocess', 'verify'))
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--repair', action='store_true')
    parser.add_argument('--rebuild-dataset-info', action='store_true')
    parser.add_argument('--max-scenes', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--max-lidars-per-scene', type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.workers < 1 or args.max_scenes < 0 or args.max_lidars_per_scene < 0:
        raise ValueError('workers must be positive and limits cannot be negative')
    raw_test_root, groups = prepare_groups(
        args.raw_root, args.output_root, args.rebuild_dataset_info,
        args.max_scenes, args.max_lidars_per_scene)
    if args.command == 'verify':
        verify_groups(args.output_root, groups)
        return
    jobs = list(groups.items())
    if not jobs:
        raise ValueError('No daytime nuScenes test scenes were selected')
    with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            initializer=initialize_worker,
            initargs=(raw_test_root, args.output_root, args.repair)) as executor:
        list(executor.map(process_scene, jobs))
    verify_groups(args.output_root, groups)


if __name__ == '__main__':
    main()
