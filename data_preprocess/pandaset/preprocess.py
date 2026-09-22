"""Prepare and verify PandaSet for the unchanged ZIL dataset loader."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

# Set before importing NumPy/Open3D; workers process sequences independently.
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from PIL import Image
from geometry import (
    DEFAULT_TEST_SEQUENCES, PANDASET_POSE_FROM_MAIN_PANDAR64,
    camera_intrinsics_to_matrix, ego_vehicle_mask_flu, estimate_surface_normals,
    find_nearest_timestamp, make_depth_map, pose_to_matrix, resize_image,
    transform_points,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = REPOSITORY_ROOT / 'data_preprocess' / 'pandaset' / 'raw'
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'data' / 'pandaset_processed'

FORMAT = 'zil.pandaset.prepared.v1'
PRODUCTS = {'pc': '.npy', 'intensity_normals': '.npy', 'img': '.png',
            'depth': '.npy', 'cam': '.npz', 'meta': '.npz'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def inputs_for(raw, sequence):
    scene = raw / sequence
    cam = scene / 'camera' / 'front_camera'
    lidar = scene / 'lidar'
    meta = {key: read_json(directory / name) for key, directory, name in [
        ('lidar_poses', lidar, 'poses.json'), ('lidar_times', lidar, 'timestamps.json'),
        ('camera_poses', cam, 'poses.json'), ('camera_times', cam, 'timestamps.json'),
        ('intrinsics', cam, 'intrinsics.json')]}
    n = len(meta['lidar_times'])
    m = len(meta['camera_times'])
    if n != 80 or m != 80 or len(meta['lidar_poses']) != n or len(meta['camera_poses']) != m:
        raise ValueError(f'{sequence}: expected 80 complete LiDAR and camera frames; download may be incomplete')
    for key in ('lidar_times', 'camera_times'):
        times = np.asarray(meta[key], dtype=np.float64)
        if not np.isfinite(times).all():
            raise ValueError(f'{sequence}: invalid {key}')
        # Some original camera streams contain repeated timestamps (e.g. 054).
        # Preserve file order and the reference argmin pairing; never interpolate.
        if not np.allclose(np.diff(times), 0.1, atol=0.02, rtol=0):
            print(f'[{sequence}] {key}: irregular timestamps; preserving nearest-camera pairing', flush=True)
    lidar_files = []
    for i in range(n):
        options = [lidar / f'{i:02d}{ext}' for ext in ('.pkl', '.pkl.gz')]
        present = [p for p in options if p.is_file()]
        if len(present) != 1:
            raise ValueError(f'{sequence}/{i:02d}: expected exactly one .pkl or .pkl.gz')
        lidar_files.append(present[0])
    images = [cam / f'{i:02d}.jpg' for i in range(m)]
    if not all(p.is_file() for p in images):
        raise ValueError(f'{sequence}: incomplete front_camera JPEG files')
    metadata_files = [lidar / 'poses.json', lidar / 'timestamps.json',
                      cam / 'poses.json', cam / 'timestamps.json', cam / 'intrinsics.json']
    # Metadata hashes plus frame stat identities avoid rereading every raw LiDAR
    # on each resume. Every frame also records the consumed raw bytes' SHA-256.
    identity = {'metadata': {str(p.relative_to(scene)): digest(p) for p in metadata_files},
                'files': {str(p.relative_to(scene)): [p.stat().st_size, p.stat().st_mtime_ns]
                          for p in lidar_files + images}}
    return meta, lidar_files, images, identity


def validate_frame(scene, name):
    pc = np.load(scene / 'pc' / f'{name}.npy', allow_pickle=False)
    normals = np.load(scene / 'intensity_normals' / f'{name}.npy', allow_pickle=False)
    depth = np.load(scene / 'depth' / f'{name}.npy', allow_pickle=False)
    with Image.open(scene / 'img' / f'{name}.png') as image:
        image.load()
        size = image.size
        if image.mode != 'RGB':
            raise ValueError('Expected RGB image')
    if pc.ndim != 2 or pc.shape[1] != 4 or not len(pc) or normals.shape != pc.shape:
        raise ValueError(f'{scene}/{name}: invalid point/normal shapes')
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (pc, normals, depth)):
        raise ValueError('Expected finite float32 arrays')
    if depth.shape != (size[1], size[0]) or not (depth >= 0).all() or not np.any(depth > 0):
        raise ValueError('Invalid sparse depth')
    if not np.array_equal(pc[:, 3], normals[:, 0]) or not ((pc[:, 3] >= 0) & (pc[:, 3] <= 255)).all():
        raise ValueError('Invalid raw intensity')
    if not np.allclose(np.linalg.norm(normals[:, 1:], axis=1), 1, atol=1e-4) or np.any(normals[:, 3] < -1e-6):
        raise ValueError('Invalid upward unit normals')
    with np.load(scene / 'cam' / f'{name}.npz', allow_pickle=False) as cam:
        K = cam['intrinsics']
        if K.shape != (3, 3) or not np.isfinite(K).all() or not np.allclose(K[2], [0, 0, 1]) or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('Invalid intrinsics')
        for key in ('lidar2cam', 'cam2world'):
            T = cam[key]
            if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError(f'Invalid {key}')
            if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=2e-6) or abs(np.linalg.det(T[:3, :3]) - 1) > 2e-6:
                raise ValueError(f'Invalid {key} rotation')
    with np.load(scene / 'meta' / f'{name}.npz', allow_pickle=False) as meta:
        if int(meta['lidar_sensor_id']) != 0 or float(meta['time_diff']) > 0.06:
            raise ValueError('Invalid sensor/timestamp pairing')
    return len(pc)


def checked_record(scene, record):
    if record['status'] == 'skipped':
        if record.get('reason') not in {'timestamp_gap', 'empty_points', 'insufficient_projection'}:
            raise ValueError('Invalid skip reason')
        return
    if record['status'] != 'saved':
        raise ValueError('Invalid frame status')
    name = record['name']
    expected = {f'{kind}/{name}{ext}' for kind, ext in PRODUCTS.items()}
    if set(record['sha256']) != expected:
        raise ValueError(f'Incomplete output manifest: {scene}/{name}')
    for rel, value in record['sha256'].items():
        if digest(scene / rel) != value:
            raise ValueError(f'Checksum mismatch: {scene / rel}; rerun preprocess --repair')
    validate_frame(scene, name)



def revalidate_inputs(scene, raw_scene, old, new):
    """Accept a compression/mtime change only when consumed payload bytes match."""
    if old['metadata'] != new['metadata']:
        raise ValueError(f'{scene}: raw poses, timestamps or intrinsics changed')
    old_files, new_files = old['files'], new['files']
    def logical(name):
        return name[:-3] if name.endswith('.pkl.gz') else name
    if {logical(n) for n in old_files} != {logical(n) for n in new_files}:
        raise ValueError(f'{scene}: raw frame membership changed')
    records = [read_json(p) for p in sorted((scene / 'records').glob('*.json'))]
    expected = {}
    for record in records:
        checked_record(scene, record)
        for kind, idx in [('lidar', record['lidar_idx']), ('image', record['camera_idx'])]:
            name = f'lidar/{idx:02d}.pkl' if kind == 'lidar' else f'camera/front_camera/{idx:02d}.jpg'
            expected[name] = record['raw_sha256'][kind]
    for name, old_hash in expected.items():
        old_rel = next(n for n in old_files if logical(n) == name)
        new_rel = next(n for n in new_files if logical(n) == name)
        current = raw_scene / new_rel
        before = (current.stat().st_size, current.stat().st_mtime_ns)
        # The old record hashes the actual source file, including compression.
        # A .pkl -> .pkl.gz change can additionally match the decoded pickle bytes.
        matched = digest(current) == old_hash
        if not matched and new_rel.endswith('.pkl.gz') and not old_rel.endswith('.gz'):
            with gzip.open(current, 'rb') as stream:
                matched = hashlib.file_digest(stream, 'sha256').hexdigest() == old_hash
        if not matched:
            raise ValueError(f'{scene}: input payload changed: {new_rel}; choose a separate output root')
        if before != (current.stat().st_size, current.stat().st_mtime_ns):
            raise ValueError(f'Input changed during validation: {current}')
    # The data files are unchanged. Record current archive hashes for future resumes.
    # This journal preserves the previous identity and its raw hashes for auditing.
    atomic_json(scene / 'input-revalidation.json', {'previous_input': old, 'current_input': new,
                'previous_raw_sha256': {str(r['lidar_idx']): r['raw_sha256'] for r in records}})
    for record in records:
        i, j = record['lidar_idx'], record['camera_idx']
        lidar_rel = next(n for n in new_files if logical(n) == f'lidar/{i:02d}.pkl')
        record['raw_sha256'] = {'lidar': digest(raw_scene / lidar_rel),
                               'image': digest(raw_scene / f'camera/front_camera/{j:02d}.jpg')}
        atomic_json(scene / 'records' / f'{i:06d}.json', record)
    print(f'[{scene.name}] verified identical repacked inputs for {len(records)} consumed frames', flush=True)


def process_scene(job):
    raw, output, sequence, limit, repair, signature, revalidate = job
    raw, output = Path(raw), Path(output)
    if sequence not in DEFAULT_TEST_SEQUENCES:
        raise ValueError(f'Not a PandaSet benchmark sequence: {sequence}')
    split = 'test'
    scene = output / split / sequence
    scene.mkdir(parents=True, exist_ok=True)
    meta, lidar_files, images, identity = inputs_for(raw, sequence)
    plan = {'format': FORMAT, 'recipe': signature, 'input': identity}
    plan_path = scene / 'input.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        old_plan = read_json(plan_path)
        if not revalidate or old_plan['recipe'] != signature:
            raise ValueError(f'{scene}: inputs or recipe changed; for identical repacked inputs use --revalidate-inputs, otherwise a separate output directory')
        revalidate_inputs(scene, raw / sequence, old_plan['input'], identity)
    if not plan_path.exists() and any(scene.iterdir()):
        raise ValueError(f'{scene}: refusing to adopt an unverified output directory')
    atomic_json(plan_path, plan)
    for kind in [*PRODUCTS, 'records']:
        (scene / kind).mkdir(exist_ok=True)
    K = camera_intrinsics_to_matrix(SimpleNamespace(**meta['intrinsics']), 0.5)
    saved, reused, skipped = 0, 0, 0
    records = []
    for i in range(min(limit or 80, 80)):
        record_path = scene / 'records' / f'{i:06d}.json'
        if record_path.exists():
            record = read_json(record_path)
            if record['status'] == 'saved' and record['name'] != f'{saved:06d}':
                raise ValueError('Non-contiguous saved frame mapping')
            try:
                checked_record(scene, record)
                records.append(record)
                saved += record['status'] == 'saved'
                skipped += record['status'] == 'skipped'
                reused += 1
                continue
            except (OSError, ValueError, KeyError):
                if not repair:
                    raise
        j, dt = find_nearest_timestamp(meta['camera_times'], meta['lidar_times'][i])
        before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in (lidar_files[i], images[j])}
        record = {'lidar_idx': i, 'camera_idx': j, 'time_diff': dt,
                  'raw_sha256': {'lidar': digest(lidar_files[i]), 'image': digest(images[j])}}
        reason = None
        if dt > 0.06:
            reason = 'timestamp_gap'
        else:
            # PandaSet serializes pandas DataFrames; read only trusted dataset files.
            frame = pd.read_pickle(lidar_files[i])
            frame = frame.loc[frame['d'] == 0]
            world = frame.loc[:, ['x', 'y', 'z']].to_numpy(dtype=np.float64)
            intensity = frame.loc[:, ['i']].to_numpy(dtype=np.float64)
            keep = np.isfinite(world).all(axis=1) & np.isfinite(intensity).reshape(-1)
            world, intensity = world[keep], intensity[keep]
            lidar2world = pose_to_matrix(meta['lidar_poses'][i]) @ PANDASET_POSE_FROM_MAIN_PANDAR64
            cam2world = pose_to_matrix(meta['camera_poses'][j])
            lidar2cam = np.linalg.inv(cam2world) @ lidar2world
            points = transform_points(np.linalg.inv(lidar2world), world)
            ego = ego_vehicle_mask_flu(points)
            points, intensity = points[~ego], intensity[~ego]
            with Image.open(images[j]) as original:
                if original.mode != 'RGB' or original.size != (1920, 1080):
                    raise ValueError(f'{images[j]}: expected original 1920x1080 RGB image')
                image = resize_image(original, 0.5)
            depth, projected = make_depth_map(points, lidar2cam, K, image.size)
            if not len(points):
                reason = 'empty_points'
            elif projected < 600:
                reason = 'insufficient_projection'
        if reason:
            record.update(status='skipped', reason=reason)
            skipped += 1
        else:
            # Replacing only known products is safe after an interrupted frame.
            name = f'{saved:06d}'
            normals = estimate_surface_normals(points)
            arrays = {'pc': np.concatenate([points, intensity], axis=1).astype(np.float32),
                      'intensity_normals': np.concatenate([intensity, normals], axis=1).astype(np.float32),
                      'depth': depth.astype(np.float32)}
            for kind, array in arrays.items():
                path = scene / kind / f'{name}.npy'
                with path.with_suffix('.tmp').open('wb') as stream:
                    np.save(stream, array)
                os.replace(path.with_suffix('.tmp'), path)
            image_path = scene / 'img' / f'{name}.png'
            image.save(image_path.with_suffix('.tmp'), format='PNG')
            os.replace(image_path.with_suffix('.tmp'), image_path)
            values = {
                'cam': dict(intrinsics=K.astype(np.float32), lidar2cam=lidar2cam.astype(np.float32), cam2world=cam2world.astype(np.float32)),
                'meta': dict(lidar_idx=np.int32(i), camera_idx=np.int32(j),
                    lidar_timestamp=np.float64(meta['lidar_times'][i]), camera_timestamp=np.float64(meta['camera_times'][j]),
                    time_diff=np.float64(dt), camera_name=np.array('front_camera'), lidar_sensor_id=np.int32(0),
                    projected_points=np.int32(projected), ego_removed_points=np.int32(ego.sum()), remove_ego_points=np.bool_(True),
                    ego_box_flu=np.array([-2, 3, -2, 2, -1, 1], dtype=np.float32),
                    lidar_frame=np.array('main_pandar64_static_calibration'),
                    pose_from_main_pandar64=PANDASET_POSE_FROM_MAIN_PANDAR64.astype(np.float32),
                    static_calibration_source=np.array('scaleapi/pandaset-devkit docs/static_extrinsic_calibration.yaml + raw poses'),
                    intensity_source=np.array('pandaset_lidar_i_raw_0_255'),
                    normal_estimation=np.array('open3d_hybrid_upward_main_pandar64'), normal_radius_m=np.float32(0.6), normal_max_nn=np.int32(30))}
            for kind, value in values.items():
                path = scene / kind / f'{name}.npz'
                with path.with_suffix('.tmp').open('wb') as stream:
                    np.savez(stream, **value)
                os.replace(path.with_suffix('.tmp'), path)
            validate_frame(scene, name)
            record.update(status='saved', name=name, points=len(points),
                          sha256={f'{kind}/{name}{ext}': digest(scene / kind / f'{name}{ext}') for kind, ext in PRODUCTS.items()})
            saved += 1
        for p in (lidar_files[i], images[j]):
            if before[str(p)] != (p.stat().st_size, p.stat().st_mtime_ns):
                raise ValueError(f'Input changed while reading: {p}')
        atomic_json(record_path, record)
        records.append(record)
    result = {'sequence': sequence, 'split': split, 'saved': saved, 'skipped': skipped,
              'examined': len(records), 'complete': len(records) == 80,
              'records_sha256': {f'{i:06d}.json': digest(scene / 'records' / f'{i:06d}.json') for i in range(len(records))}}
    atomic_json(scene / ('complete.json' if result['complete'] else 'partial.json'), result)
    print(f'[{split}/{sequence}] saved={saved} skipped={skipped} reused={reused}', flush=True)
    return result


def verify(output, sequences=None):
    results = []
    for split in ('test',):
        for scene in sorted((output / split).glob('*')):
            if not scene.is_dir() or (sequences and scene.name not in sequences):
                continue
            expected_split = 'test' if scene.name in DEFAULT_TEST_SEQUENCES else 'train'
            if split != expected_split:
                raise ValueError(f'Incorrect split: {scene}')
            completion = scene / 'complete.json'
            if not completion.exists():
                raise ValueError(f'Incomplete sequence: {scene}; resume preprocess')
            result = read_json(completion)
            records = result['records_sha256']
            if set(records) != {f'{i:06d}.json' for i in range(80)}:
                raise ValueError(f'Incomplete input coverage: {scene}')
            names = []
            for name, sha in sorted(records.items()):
                record_path = scene / 'records' / name
                if digest(record_path) != sha:
                    raise ValueError(f'Corrupt record: {record_path}')
                record = read_json(record_path)
                checked_record(scene, record)
                if record['status'] == 'saved':
                    names.append(record['name'])
            if names != [f'{i:06d}' for i in range(result['saved'])]:
                raise ValueError(f'Non-contiguous output indices: {scene}')
            for kind, ext in PRODUCTS.items():
                if {p.name for p in (scene / kind).glob('*' + ext)} != {name + ext for name in names}:
                    raise ValueError(f'Output count mismatch: {scene / kind}')
            results.append(result)
    if not results:
        raise ValueError('No complete sequences to verify')
    if sequences and set(sequences) != {r['sequence'] for r in results}:
        raise ValueError('Some requested sequences are missing from the output')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preprocess', 'verify'])
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT,
                        help='Default: ZIL/data_preprocess/pandaset/raw')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help='Default: ZIL/data/pandaset_processed')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--revalidate-inputs', action='store_true',
                        help='Hash-check repacked raw inputs before reusing outputs')
    parser.add_argument('--repair', action='store_true',
                        help='Regenerate corrupt products after validation')
    args = parser.parse_args()
    raw, output = args.raw_root.resolve(), args.output_root.resolve()
    if raw == output or raw in output.parents or output in raw.parents:
        parser.error('Raw and output directories must be separate, non-overlapping trees')
    if args.workers < 1:
        parser.error('Expected --workers >= 1')
    selected = sorted(DEFAULT_TEST_SEQUENCES)
    owner = output / 'dataset.json'
    if args.command == 'verify':
        if not owner.is_file() or read_json(owner).get('format') != FORMAT:
            parser.error('Not a ZIL PandaSet output directory')
        results = verify(output, selected)
        report = {'format': FORMAT, 'sequences': len(results),
                  'saved': sum(r['saved'] for r in results), 'results': results}
        atomic_json(output / 'verification.json', report)
        print(f'Verified {report["sequences"]} test sequences, {report["saved"]} frames')
        return
    missing = [sequence for sequence in selected if not (raw / sequence).is_dir()]
    if missing:
        parser.error('Missing PandaSet test sequences under raw root: ' + ', '.join(missing))
    # Only the fixed benchmark sequences are read, even if raw contains more.
    for sequence in selected:
        inputs_for(raw, sequence)
    if owner.exists():
        if read_json(owner).get('format') != FORMAT or read_json(owner).get('raw_root') != str(raw):
            parser.error('Output ownership/input root mismatch; choose a separate output root')
    elif output.exists() and any(output.iterdir()):
        parser.error('Refusing non-empty output directory without ZIL ownership marker')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another preprocessing process owns this output root')
        if shutil.disk_usage(output).free < 1024 ** 3:
            parser.error('Less than 1 GiB free; free disk space before continuing')
        versions = {p: importlib.metadata.version(p)
                    for p in ('numpy', 'pandas', 'Pillow', 'open3d', 'transforms3d')}
        signature = {'geometry_sha256': digest(Path(__file__).with_name('geometry.py')),
                     'preprocessor_sha256': digest(__file__), 'packages': versions,
                     'camera': 'front_camera', 'lidar_sensor_id': 0, 'image_scale': 0.5}
        atomic_json(owner, {'format': FORMAT, 'raw_root': str(raw),
                           'test_sequences': selected, 'recipe': signature})
        jobs = [(str(raw), str(output), s, 0, args.repair, signature,
                 args.revalidate_inputs) for s in selected]
        if args.workers == 1:
            results = [process_scene(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(process_scene, jobs))
        split_dir = output / 'splits'
        split_dir.mkdir(exist_ok=True)
        (split_dir / 'pandaset_test.txt').write_text(''.join(s + '\n' for s in selected))
        atomic_json(output / 'manifest.json', {'format': FORMAT,
            'test_sequences': selected, 'results': results,
            'test_split_complete': all(r['complete'] for r in results)})
        print(f'Done: {sum(r["saved"] for r in results)} frames across 9 test sequences')


if __name__ == '__main__':
    main()
