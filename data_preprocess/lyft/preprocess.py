#!/usr/bin/env python3
"""Preprocess the Lyft host-a101/a102 evaluation subset for ZIL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import cv2
import numpy as np
import open3d
from PIL import Image
from lyft_dataset_sdk.lyftdataset import LyftDataset
from lyft_dataset_sdk.utils.data_classes import LidarPointCloud, Quaternion


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SDK_ROOT = REPOSITORY_ROOT / 'data' / 'lyft_sdk'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'lyft_processed'
FORMAT = 'zil.lyft.prepared.v1'
HOSTS = {'host-a101', 'host-a102'}
PRODUCTS = {'pc': '.npy', 'intensity_normals': '.npy', 'img': '.png',
            'depth': '.npy', 'cam': '.npz'}
_CONTEXT = {}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write('\n')
    temporary.replace(path)


def atomic_npy(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, value)
    temporary.replace(path)


def atomic_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
        np.savez(handle, **values)
    temporary.replace(path)


def atomic_png(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.png', delete=False) as handle:
        temporary = Path(handle.name)
    Image.fromarray(value).save(temporary, format='PNG')
    temporary.replace(path)


def matrix_from_rotation_translation(rotation, translation):
    matrix = np.identity(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def rigid_inverse(matrix):
    inverse = np.zeros((matrix.shape[0], 4), dtype=matrix.dtype)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ matrix[:3, 3]
    if matrix.shape[0] == 4:
        inverse[3, 3] = 1.0
    return inverse


def sample_pose(lyft, sample_data):
    pose = lyft.get('ego_pose', sample_data['ego_pose_token'])
    rotation = np.asarray(Quaternion(pose['rotation']).rotation_matrix).astype(np.float32)
    translation = np.asarray(pose['translation']).astype(np.float32)
    return matrix_from_rotation_translation(rotation, translation)


def calibration(lyft, sample_data):
    calibrated = lyft.get('calibrated_sensor', sample_data['calibrated_sensor_token'])
    rotation = np.asarray(Quaternion(calibrated['rotation']).rotation_matrix).astype(np.float32)
    translation = np.asarray(calibrated['translation']).astype(np.float32)
    return matrix_from_rotation_translation(rotation, translation)


def camera_intrinsics(lyft, camera):
    calibrated = lyft.get('calibrated_sensor', camera['calibrated_sensor_token'])
    return np.asarray(calibrated['camera_intrinsic']).astype(np.float32)


def load_lidar(lyft, lidar):
    cloud = LidarPointCloud.from_file(lyft.get_sample_data_path(lidar['token']))
    return cloud.points[:3, :].astype(np.float32), cloud.points[3:4, :].astype(np.float32)


def estimate_normals(points):
    cloud = open3d.geometry.PointCloud()
    cloud.points = open3d.utility.Vector3dVector(points.T)
    cloud.estimate_normals(
        search_param=open3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))
    cloud.orient_normals_to_align_with_direction([0, 0, 1])
    return np.asarray(cloud.normals, dtype=np.float32)


def scene_host(scene):
    return '-'.join(scene['name'].split('-')[:2])


def load_groups(sdk_root, lyft):
    with (sdk_root / 'dataset_info.list').open('rb') as handle:
        dataset = pickle.load(handle)
    rows = []
    segment_counts = {}
    for global_index, item in enumerate(dataset):
        lidar = lyft.get('sample_data', item[0])
        sample = lyft.get('sample', lidar['sample_token'])
        scene = lyft.get('scene', sample['scene_token'])
        if scene_host(scene) not in HOSTS:
            raise ValueError(f'Unexpected Lyft host in dataset_info.list: {scene["name"]}')
        segment = int(item[2]) if len(item) >= 3 else 0
        segment_counts[scene['token']] = max(segment_counts.get(scene['token'], 0), segment + 1)
        rows.append((global_index, scene['token'], segment, item[0], item[1]))
    groups = {}
    for global_index, scene_token, segment, lidar_token, cameras in rows:
        output_name = (f'{scene_token}_{segment:02d}'
                       if segment_counts[scene_token] > 1 else scene_token)
        groups.setdefault(output_name, []).append((global_index, lidar_token, cameras))
    return groups


def product_paths(scene_root, name):
    return {kind: scene_root / kind / f'{name}{extension}'
            for kind, extension in PRODUCTS.items()}


def validate_saved_record(scene_root, record):
    if record['status'] != 'saved':
        return
    paths = product_paths(scene_root, record['name'])
    for kind, path in paths.items():
        if not path.is_file() or digest(path) != record['products'][kind]:
            raise ValueError(f'Corrupt processed Lyft product: {path}')


def process_frame(lyft, lidar_token, nearby_cameras):
    lidar = lyft.get('sample_data', lidar_token)
    try:
        points, intensity = load_lidar(lyft, lidar)
    except (ValueError, AssertionError, OSError) as error:
        return None, f'lidar_read_failure: {error}'
    lidar_calibration = calibration(lyft, lidar)
    lidar_pose = sample_pose(lyft, lidar)
    for camera_token in nearby_cameras['CAM_FRONT']:
        camera = lyft.get('sample_data', camera_token)
        image = np.array(Image.open(lyft.get_sample_data_path(camera_token)))
        intrinsics = camera_intrinsics(lyft, camera)
        image = cv2.resize(
            image,
            (int(round(image.shape[1] * 0.5)), int(round(image.shape[0] * 0.5))),
            interpolation=cv2.INTER_LINEAR,
        )
        intrinsics = 0.5 * intrinsics
        intrinsics[2, 2] = 1
        camera_calibration = calibration(lyft, camera)
        camera_pose = sample_pose(lyft, camera)
        lidar2cam = np.dot(
            rigid_inverse(camera_calibration),
            np.dot(rigid_inverse(camera_pose), np.dot(lidar_pose, lidar_calibration)),
        )
        camera_points = lidar2cam[:3, :3] @ points + lidar2cam[:3, 3:]
        uvz = intrinsics @ camera_points
        depth = uvz[2, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = uvz[:2, :] / uvz[2:, :]
        height, width = image.shape[:2]
        inside = ((depth > 0) & (uv[0] >= 0) & (uv[0] <= width - 1) &
                  (uv[1] >= 0) & (uv[1] <= height - 1))
        if np.sum(inside) <= 600 or not np.isfinite(camera_pose).all():
            continue
        normals = estimate_normals(points)
        intensity_normals = np.concatenate((intensity.T, normals), axis=1).astype(np.float32)
        cam2world = camera_pose @ camera_calibration
        valid = inside & np.isfinite(uv[0]) & np.isfinite(uv[1])
        u = uv[0, valid].astype(np.int32)
        v = uv[1, valid].astype(np.int32)
        valid_depth = depth[valid]
        depth_map = np.zeros((height, width), dtype=np.float32)
        far_to_near = np.argsort(valid_depth)[::-1]
        depth_map[v[far_to_near], u[far_to_near]] = valid_depth[far_to_near]
        return {
            'pc': points.T.astype(np.float32),
            'intensity_normals': intensity_normals,
            'img': image,
            'depth': depth_map,
            'intrinsics': intrinsics,
            'lidar2cam': lidar2cam,
            'cam2world': cam2world,
            'camera_token': camera_token,
        }, None
    return None, 'no_front_camera_with_sufficient_projection'


def init_worker(sdk_root, output_root, signature, repair):
    _CONTEXT['sdk_root'] = Path(sdk_root)
    _CONTEXT['output_root'] = Path(output_root)
    _CONTEXT['signature'] = signature
    _CONTEXT['repair'] = repair
    _CONTEXT['lyft'] = LyftDataset(
        data_path=sdk_root, json_path=str(Path(sdk_root) / 'v1.01-train'), verbose=False)


def process_scene(job):
    scene_name, rows, full_scene = job
    lyft = _CONTEXT['lyft']
    scene_root = _CONTEXT['output_root'] / 'test' / scene_name
    record_root = scene_root / 'records'
    record_root.mkdir(parents=True, exist_ok=True)
    saved = skipped = reused = 0
    for local_index, (global_index, lidar_token, nearby_cameras) in enumerate(rows):
        record_path = record_root / f'{local_index:06d}.json'
        existing = None
        if record_path.is_file():
            existing = read_json(record_path)
            if (existing.get('lidar_token') != lidar_token or
                    existing.get('global_index') != global_index):
                raise ValueError(f'Record/input mismatch: {record_path}')
            try:
                validate_saved_record(scene_root, existing)
            except ValueError:
                if not _CONTEXT['repair']:
                    raise
            else:
                if existing['status'] == 'saved':
                    if existing['name'] != f'{saved:06d}':
                        raise ValueError(f'Non-contiguous reused frame: {record_path}')
                    saved += 1
                else:
                    skipped += 1
                reused += 1
                continue
        products, reason = process_frame(lyft, lidar_token, nearby_cameras)
        record = {'global_index': global_index, 'lidar_token': lidar_token}
        if products is None:
            record.update({'status': 'skipped', 'reason': reason})
            skipped += 1
        else:
            name = f'{saved:06d}'
            paths = product_paths(scene_root, name)
            atomic_npy(paths['pc'], products['pc'])
            atomic_npy(paths['intensity_normals'], products['intensity_normals'])
            atomic_png(paths['img'], products['img'])
            atomic_npy(paths['depth'], products['depth'])
            atomic_npz(paths['cam'], intrinsics=products['intrinsics'],
                       lidar2cam=products['lidar2cam'], cam2world=products['cam2world'])
            record.update({'status': 'saved', 'name': name,
                           'camera_token': products['camera_token'],
                           'products': {kind: digest(path) for kind, path in paths.items()}})
            saved += 1
        atomic_json(record_path, record)
    result = {'scene': scene_name, 'inputs': len(rows), 'saved': saved,
              'skipped': skipped, 'reused': reused, 'complete': full_scene}
    marker = 'complete.json' if full_scene else 'partial.json'
    atomic_json(scene_root / marker, result)
    print(f'[test/{scene_name}] saved={saved} skipped={skipped} reused={reused}', flush=True)
    return result


def verify_scene(output_root, result):
    scene_root = output_root / 'test' / result['scene']
    marker = scene_root / ('complete.json' if result['complete'] else 'partial.json')
    if read_json(marker) != result:
        raise ValueError(f'Changed Lyft scene marker: {marker}')
    records = []
    for index in range(result['inputs']):
        record_path = scene_root / 'records' / f'{index:06d}.json'
        if not record_path.is_file():
            raise FileNotFoundError(f'Missing Lyft record: {record_path}')
        record = read_json(record_path)
        validate_saved_record(scene_root, record)
        records.append(record)
    names = [record['name'] for record in records if record['status'] == 'saved']
    if names != [f'{index:06d}' for index in range(result['saved'])]:
        raise ValueError(f'Non-contiguous Lyft outputs: {scene_root}')
    expected_names = set(names)
    for kind, extension in PRODUCTS.items():
        actual = {path.stem for path in (scene_root / kind).glob(f'*{extension}')}
        if actual != expected_names:
            raise ValueError(f'Unexpected files in {scene_root / kind}')
    for name in names:
        pc = np.load(scene_root / 'pc' / f'{name}.npy', mmap_mode='r')
        values = np.load(scene_root / 'intensity_normals' / f'{name}.npy', mmap_mode='r')
        depth = np.load(scene_root / 'depth' / f'{name}.npy', mmap_mode='r')
        with np.load(scene_root / 'cam' / f'{name}.npz') as camera:
            matrices = [camera['intrinsics'], camera['lidar2cam'], camera['cam2world']]
        with Image.open(scene_root / 'img' / f'{name}.png') as image:
            image_size = image.size
        if pc.ndim != 2 or pc.shape[1] != 3 or values.shape != (pc.shape[0], 4):
            raise ValueError(f'Invalid Lyft point arrays: {scene_root}/{name}')
        if depth.shape != (image_size[1], image_size[0]):
            raise ValueError(f'Lyft image/depth shape mismatch: {scene_root}/{name}')
        if matrices[0].shape != (3, 3) or any(value.shape != (4, 4) for value in matrices[1:]):
            raise ValueError(f'Invalid Lyft camera matrices: {scene_root}/{name}')
        if not all(np.isfinite(value).all() for value in (pc, values, depth, *matrices)):
            raise ValueError(f'Non-finite Lyft output: {scene_root}/{name}')


def verify(output_root):
    owner = read_json(output_root / 'dataset.json')
    manifest = read_json(output_root / 'manifest.json')
    if owner.get('format') != FORMAT or manifest.get('format') != FORMAT:
        raise ValueError('Not a ZIL Lyft processed directory')
    results = manifest['results']
    if not results:
        raise ValueError('No Lyft scenes to verify')
    for result in results:
        verify_scene(output_root, result)
    report = {'format': FORMAT, 'scenes': len(results),
              'saved': sum(result['saved'] for result in results),
              'complete': manifest['full_dataset'] and all(result['complete'] for result in results)}
    atomic_json(output_root / 'verification.json', report)
    print(f'Verified {report["scenes"]} Lyft scenes and {report["saved"]} frames')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('preprocess', 'verify'))
    parser.add_argument('--sdk-root', type=Path, default=DEFAULT_SDK_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--repair', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.max_frames < 0:
        parser.error('--workers must be positive and --max-frames nonnegative')
    if args.max_frames and not args.scene:
        parser.error('--max-frames requires --scene')
    sdk_root = args.sdk_root.resolve()
    output_root = args.output_root.resolve()
    if sdk_root == output_root or sdk_root in output_root.parents or output_root in sdk_root.parents:
        parser.error('Organized and processed directories must not overlap')
    if args.command == 'verify':
        verify(output_root)
        return
    sdk_owner = read_json(sdk_root / 'dataset.json')
    if sdk_owner.get('format') != 'zil.lyft.sdk.v1':
        parser.error('Run organize.py before Lyft preprocessing')
    lyft = LyftDataset(data_path=str(sdk_root),
                       json_path=str(sdk_root / 'v1.01-train'), verbose=False)
    groups = load_groups(sdk_root, lyft)
    if args.scene:
        unknown = sorted(set(args.scene) - set(groups))
        if unknown:
            parser.error('Unknown Lyft scene: ' + ', '.join(unknown))
        groups = {name: groups[name] for name in args.scene}
    jobs = []
    for name, rows in groups.items():
        selected_rows = rows[:args.max_frames] if args.max_frames else rows
        jobs.append((name, selected_rows, len(selected_rows) == len(rows)))
    signature = {
        'preprocessor_sha256': digest(__file__),
        'packages': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'Pillow', 'open3d', 'opencv-python', 'lyft-dataset-sdk')},
        'camera': 'CAM_FRONT', 'image_scale': 0.5, 'hosts': sorted(HOSTS),
    }
    owner_path = output_root / 'dataset.json'
    if owner_path.is_file():
        owner = read_json(owner_path)
        if (owner.get('format') != FORMAT or owner.get('sdk_root') != str(sdk_root) or
                owner.get('recipe') != signature):
            parser.error('Processed output ownership or recipe mismatch; use another output root')
    elif output_root.exists() and any(output_root.iterdir()):
        parser.error('Refusing non-empty output directory without a ZIL marker')
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(owner_path, {'format': FORMAT, 'sdk_root': str(sdk_root),
                             'recipe': signature})
    with (output_root / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another Lyft preprocessing process owns this output directory')
        if args.workers == 1:
            init_worker(str(sdk_root), str(output_root), signature, args.repair)
            results = [process_scene(job) for job in jobs]
        else:
            context = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(
                    max_workers=args.workers, mp_context=context,
                    initializer=init_worker,
                    initargs=(str(sdk_root), str(output_root), signature, args.repair)) as pool:
                results = list(pool.map(process_scene, jobs))
    split_root = output_root / 'splits'
    split_root.mkdir(exist_ok=True)
    (split_root / 'lyft_test.txt').write_text(''.join(result['scene'] + '\n' for result in results))
    manifest = {'format': FORMAT, 'full_dataset': not args.scene and not args.max_frames,
                'results': results}
    atomic_json(output_root / 'manifest.json', manifest)
    print(f'Done: {sum(result["saved"] for result in results)} frames across {len(results)} scenes')


if __name__ == '__main__':
    main()
