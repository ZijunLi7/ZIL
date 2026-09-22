#!/usr/bin/env python3
"""Convert a flat Kaggle Lyft download into the SDK layout used by ZIL."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickle

import numpy as np
from pyquaternion import Quaternion


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = REPOSITORY_ROOT / 'data_preprocess' / 'lyft' / 'raw'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'lyft_sdk'
FORMAT = 'zil.lyft.sdk.v1'
HOSTS = {'host-a101', 'host-a102'}
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK',
           'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
TABLES = ('attribute', 'calibrated_sensor', 'category', 'ego_pose', 'log', 'map',
          'sample', 'sample_data', 'scene', 'sensor', 'visibility', 'instance',
          'sample_annotation')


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


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def scene_host(scene):
    return '-'.join(scene['name'].split('-')[:2])


def local_media_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or len(path.parts) != 2:
        raise ValueError(f'Unexpected Lyft media path: {name}')
    folder = path.parts[0]
    if folder.startswith('train_'):
        folder = folder[len('train_'):]
    if folder not in ('images', 'lidar', 'maps'):
        raise ValueError(f'Unexpected Lyft media folder: {folder}')
    return str(PurePosixPath(folder) / path.name)


def validate_relations(tables):
    tokens = {name: {row['token'] for row in rows} for name, rows in tables.items()}
    for name, rows in tables.items():
        if len(rows) != len(tokens[name]):
            raise ValueError(f'Duplicate tokens in {name}.json')
    relations = {
        'scene': {'log_token': 'log', 'first_sample_token': 'sample',
                  'last_sample_token': 'sample'},
        'sample': {'scene_token': 'scene', 'prev': 'sample', 'next': 'sample'},
        'sample_data': {'sample_token': 'sample', 'ego_pose_token': 'ego_pose',
                        'calibrated_sensor_token': 'calibrated_sensor',
                        'prev': 'sample_data', 'next': 'sample_data'},
        'calibrated_sensor': {'sensor_token': 'sensor'},
        'sample_annotation': {'sample_token': 'sample', 'instance_token': 'instance',
                              'prev': 'sample_annotation', 'next': 'sample_annotation',
                              'visibility_token': 'visibility'},
        'instance': {'category_token': 'category',
                     'first_annotation_token': 'sample_annotation',
                     'last_annotation_token': 'sample_annotation'},
    }
    for name, fields in relations.items():
        for row in tables[name]:
            for field, target in fields.items():
                if row.get(field) and row[field] not in tokens[target]:
                    raise ValueError(f'Dangling relation: {name}.{field}={row[field]}')
    for row in tables['sample_annotation']:
        if not set(row.get('attribute_tokens', ())) <= tokens['attribute']:
            raise ValueError('Dangling sample annotation attribute')
    mapped_logs = {token for row in tables['map'] for token in row['log_tokens']}
    if mapped_logs != tokens['log']:
        raise ValueError('Map/log coverage mismatch')


def select_tables(source):
    selected = {}
    selected['scene'] = [row for row in source['scene'] if scene_host(row) in HOSTS]
    if not selected['scene']:
        raise ValueError('No host-a101/a102 scenes found in train_data')
    scene_tokens = {row['token'] for row in selected['scene']}
    selected['sample'] = [row for row in source['sample']
                          if row['scene_token'] in scene_tokens]
    sample_tokens = {row['token'] for row in selected['sample']}
    selected['sample_data'] = [copy.deepcopy(row) for row in source['sample_data']
                               if row['sample_token'] in sample_tokens]
    for row in selected['sample_data']:
        if PurePosixPath(row['filename']).name.split('_')[0] not in HOSTS:
            raise ValueError('Scene and media host mismatch')
        row['filename'] = local_media_name(row['filename'])
    for table, parent, key in (
            ('ego_pose', 'sample_data', 'ego_pose_token'),
            ('calibrated_sensor', 'sample_data', 'calibrated_sensor_token'),
            ('sensor', 'calibrated_sensor', 'sensor_token'),
            ('log', 'scene', 'log_token')):
        keep = {row[key] for row in selected[parent]}
        selected[table] = [row for row in source[table] if row['token'] in keep]
    selected['sample_annotation'] = [row for row in source['sample_annotation']
                                     if row['sample_token'] in sample_tokens]
    instance_tokens = {row['instance_token'] for row in selected['sample_annotation']}
    selected['instance'] = [row for row in source['instance']
                            if row['token'] in instance_tokens]
    log_tokens = {row['token'] for row in selected['log']}
    selected['map'] = []
    for source_row in source['map']:
        if log_tokens.intersection(source_row['log_tokens']):
            row = copy.deepcopy(source_row)
            row['log_tokens'] = [token for token in row['log_tokens']
                                 if token in log_tokens]
            row['filename'] = local_media_name(row['filename'])
            selected['map'].append(row)
    for table in ('category', 'attribute', 'visibility'):
        selected[table] = source[table]
    validate_relations(selected)
    return selected


def pose_matrices(tables):
    poses = {}
    for row in tables['ego_pose']:
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(Quaternion(row['rotation']).rotation_matrix).astype(np.float32)
        pose[:3, 3] = np.asarray(row['translation']).astype(np.float32)
        poses[row['token']] = pose
    return poses


def build_dataset_info(tables):
    """Match the established frame and nearby-camera organization."""
    by_token = {name: {row['token']: row for row in rows}
                for name, rows in tables.items()}
    sample_data = {row['token']: {} for row in tables['sample']}
    for row in tables['sample_data']:
        sensor = by_token['sensor'][
            by_token['calibrated_sensor'][row['calibrated_sensor_token']]['sensor_token']]
        if row['is_key_frame']:
            sample_data[row['sample_token']][sensor['channel']] = row['token']
    poses = pose_matrices(tables)
    result = []
    for scene in tables['scene']:
        token = sample_data[scene['first_sample_token']]['LIDAR_TOP']
        segment = 0
        previous_timestamp = None
        visited = set()
        while token:
            if token in visited:
                raise ValueError('Cyclic LiDAR sample_data chain')
            visited.add(token)
            lidar = by_token['sample_data'][token]
            if (previous_timestamp is not None and
                    abs(lidar['timestamp'] - previous_timestamp) / 1e6 > 1.0):
                segment += 1
            previous_timestamp = lidar['timestamp']
            lidar_pose = poses[lidar['ego_pose_token']]
            inverse_pose = np.eye(4)
            inverse_pose[:3, :3] = lidar_pose[:3, :3].T
            inverse_pose[:3, 3] = -inverse_pose[:3, :3] @ lidar_pose[:3, 3]
            nearby_cameras = {}
            for channel in CAMERAS:
                initial = by_token['sample_data'][sample_data[lidar['sample_token']][channel]]
                nearby = [initial['token']]
                for direction in ('next', 'prev'):
                    next_token = initial[direction]
                    if not next_token:
                        continue
                    camera = by_token['sample_data'][next_token]
                    seen = {initial['token'], next_token}
                    # The established organization deliberately starts with the
                    # second neighbour after the key frame.
                    while camera[direction]:
                        next_token = camera[direction]
                        if next_token in seen:
                            raise ValueError('Cyclic camera sample_data chain')
                        seen.add(next_token)
                        camera = by_token['sample_data'][next_token]
                        relative = inverse_pose @ poses[camera['ego_pose_token']]
                        if np.linalg.norm(relative[:3, 3]) >= 10:
                            break
                        nearby.append(camera['token'])
                nearby_cameras[channel] = nearby
            result.append((token, nearby_cameras, segment))
            token = lidar['next']
    return result


def ensure_media_links(raw_root, output_root):
    for target_name, source_name in (('images', 'train_images'),
                                     ('lidar', 'train_lidar'),
                                     ('maps', 'train_maps')):
        source = raw_root / source_name
        if not source.is_dir():
            raise FileNotFoundError(f'Missing Lyft raw directory: {source}')
        target = output_root / target_name
        relative = Path(os.path.relpath(source, target.parent))
        if target.is_symlink():
            if target.resolve() == source.resolve():
                continue
            target.unlink()
        elif target.exists():
            raise ValueError(f'Refusing existing non-link path: {target}')
        target.symlink_to(relative, target_is_directory=True)


def organize(raw_root, output_root):
    metadata_root = raw_root / 'train_data'
    missing = [metadata_root / f'{name}.json' for name in TABLES
               if not (metadata_root / f'{name}.json').is_file()]
    if missing:
        raise FileNotFoundError(f'Missing Lyft metadata file: {missing[0]}')
    owner = output_root / 'dataset.json'
    if output_root.exists() and any(output_root.iterdir()) and not owner.is_file():
        raise ValueError(f'Refusing non-empty unowned output directory: {output_root}')
    output_root.mkdir(parents=True, exist_ok=True)
    if owner.is_file():
        current = read_json(owner)
        if current.get('format') != FORMAT or current.get('raw_root') != str(raw_root):
            raise ValueError('Organized Lyft directory belongs to another input')
    atomic_json(owner, {'format': FORMAT, 'raw_root': str(raw_root),
                        'hosts': sorted(HOSTS)})
    source = {name: read_json(metadata_root / f'{name}.json') for name in TABLES}
    tables = select_tables(source)
    version_root = output_root / 'v1.01-train'
    for name in TABLES:
        atomic_json(version_root / f'{name}.json', tables[name])
    ensure_media_links(raw_root, output_root)
    referenced_media = {row['filename'] for row in tables['sample_data'] + tables['map']}
    missing_media = [name for name in sorted(referenced_media)
                     if not (output_root / name).is_file()]
    if missing_media:
        raise FileNotFoundError(f'Missing referenced Lyft media: {missing_media[0]}')
    info = build_dataset_info(tables)
    info_path = output_root / 'dataset_info.list'
    temporary = info_path.with_name(info_path.name + '.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(info, handle)
    temporary.replace(info_path)
    metadata_hashes = {name: digest(version_root / f'{name}.json') for name in TABLES}
    manifest = {'format': FORMAT, 'hosts': sorted(HOSTS),
                'table_counts': {name: len(rows) for name, rows in tables.items()},
                'metadata_sha256': metadata_hashes, 'media_files': len(referenced_media),
                'dataset_info_entries': len(info)}
    atomic_json(output_root / 'manifest.json', manifest)
    print(f'Organized {len(tables["scene"])} Lyft scenes and {len(info)} LiDAR frames')


def verify(output_root):
    owner = read_json(output_root / 'dataset.json')
    manifest = read_json(output_root / 'manifest.json')
    if owner.get('format') != FORMAT or manifest.get('format') != FORMAT:
        raise ValueError('Not a ZIL Lyft SDK directory')
    version_root = output_root / 'v1.01-train'
    tables = {name: read_json(version_root / f'{name}.json') for name in TABLES}
    validate_relations(tables)
    if {scene_host(row) for row in tables['scene']} - HOSTS:
        raise ValueError('Organized metadata contains an unexpected host')
    for name, expected in manifest['metadata_sha256'].items():
        if digest(version_root / f'{name}.json') != expected:
            raise ValueError(f'Changed organized metadata: {name}.json')
    media = {row['filename'] for row in tables['sample_data'] + tables['map']}
    missing = [name for name in sorted(media) if not (output_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing organized Lyft media: {missing[0]}')
    with (output_root / 'dataset_info.list').open('rb') as handle:
        info = pickle.load(handle)
    if len(info) != manifest['dataset_info_entries'] or any(len(row) != 3 for row in info):
        raise ValueError('Invalid dataset_info.list')
    print(f'Verified {len(tables["scene"])} Lyft scenes and {len(info)} LiDAR frames')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('organize', 'verify'))
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    if raw_root == output_root or raw_root in output_root.parents or output_root in raw_root.parents:
        parser.error('Raw and organized directories must not overlap')
    if args.command == 'organize':
        organize(raw_root, output_root)
    else:
        verify(output_root)


if __name__ == '__main__':
    main()
