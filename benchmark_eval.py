"""ZIL-only evaluation on prepared local datasets."""
import argparse
from collections import defaultdict
import importlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from zil.checkpoint import DEFAULT_MODEL_ID, resolve_checkpoint

def compute_rte(pred_pose: np.ndarray, gt_pose: np.ndarray) -> float:
    """Relative Translation Error (meters).

    Matches official VP2P/CoFiI2P convention:
        P_diff = inv(P_pred) @ P_gt
        t_diff = ||P_diff[:3, 3]||
    Mathematically equivalent to ||pred_t - gt_t||.
    """
    P_diff = np.linalg.inv(pred_pose) @ gt_pose
    return float(np.linalg.norm(P_diff[:3, 3]))

def compute_rre(pred_pose: np.ndarray, gt_pose: np.ndarray) -> float:
    """Relative Rotation Error (degrees).

    Matches official VP2P/CoFiI2P convention:
        P_diff = inv(P_pred) @ P_gt
        RRE = sum(abs(Euler_angles(P_diff[:3,:3], order='xzy')))

    This is the sum of absolute Euler angle decomposition, NOT the
    geodesic (axis-angle) rotation angle.  The Euler-sum is typically
    1.3-1.6x larger than the geodesic angle.
    """
    P_diff = np.linalg.inv(pred_pose) @ gt_pose
    R_diff = P_diff[:3, :3]
    angles = Rotation.from_matrix(R_diff).as_euler('xzy', degrees=True)
    return float(np.sum(np.abs(angles)))

def evaluate_sample(pred: dict, gt_pose: np.ndarray) -> dict:
    """Compute RTE and RRE for one sample."""
    pred_pose = pred['pred_pose']
    return {
        'rte': compute_rte(pred_pose, gt_pose),
        'rre': compute_rre(pred_pose, gt_pose),
    }

SUPPORTED = {'KITTI': ('kitti', 'BenchmarkKITTIDataset'), 'KITTI360': ('kitti360', 'BenchmarkKITTI360Dataset'), 'Lyft': ('lyft', 'BenchmarkLyftDataset'), 'PandaSet': ('pandaset', 'BenchmarkPandaSetDataset'), 'Nuscenes': ('nuscenes', 'BenchmarkNuscenesDataset')}
DEFAULT_DATA_DIR = Path('data')
DATASET_SUBDIRS = {
    'KITTI': 'KITTI_processed/dataset',
    'KITTI360': 'kitti360_processed',
    'Lyft': 'lyft_processed',
    'PandaSet': 'pandaset_processed',
    'Nuscenes': 'nuscenes_processed',
}
RR_RTE_THRESHOLD_M = 2.0
RR_RRE_THRESHOLD_DEG = 5.0


def compute_rr(rte_values, rre_values) -> float:
    """Registration recall (%) under RTE < 2 m and RRE < 5 degrees."""
    rte = np.asarray(rte_values, dtype=np.float64)
    rre = np.asarray(rre_values, dtype=np.float64)
    if rte.shape != rre.shape or rte.size == 0:
        raise ValueError('RR requires non-empty RTE/RRE arrays with matching shapes')
    return float(np.mean(
        (rte < RR_RTE_THRESHOLD_M) & (rre < RR_RRE_THRESHOLD_DEG)
    ) * 100.0)


def resolve_data_roots(datasets, data_root=None, data_roots=None):
    """Resolve explicit overrides or ./data/<processed-directory>, without loading datasets."""
    if not datasets or any(name not in SUPPORTED for name in datasets):
        raise ValueError(f'Expected dataset names from: {", ".join(SUPPORTED)}')
    if len(set(datasets)) != len(datasets):
        raise ValueError('Duplicate dataset names are not allowed')
    if data_root is not None:
        if len(datasets) != 1:
            raise ValueError('--data-root requires exactly one dataset; use --data-roots or the ./data defaults')
        roots = {datasets[0]: data_root}
        base = Path.cwd()
    elif data_roots is not None:
        config = Path(data_roots).expanduser()
        if not config.is_file():
            raise ValueError(f'Dataset path config not found: {config}')
        roots = json.loads(config.read_text())
        if not isinstance(roots, dict):
            raise ValueError(f'{config} must contain a JSON object mapping dataset names to paths')
        base = config.resolve().parent
    else:
        roots = {name: str(DEFAULT_DATA_DIR / DATASET_SUBDIRS[name]) for name in datasets}
        base = Path.cwd()
    missing = [name for name in datasets if not isinstance(roots.get(name), str) or not roots[name].strip()]
    if missing:
        raise ValueError(f'Missing dataset paths for: {", ".join(missing)}')
    resolved = {}
    for name in datasets:
        path = Path(roots[name]).expanduser()
        path = (base / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_dir():
            raise ValueError(f'{name} prepared dataset root does not exist: {path}. '
                             'Link the processed folder under ./data, or override with --data-root / --data-roots.')
        resolved[name] = str(path)
    return resolved

def create_benchmark_dataset(dataset_name, data_root, **kwargs):
    if dataset_name not in SUPPORTED:
        raise ValueError(f'Expected one of {list(SUPPORTED)}')
    if not data_root:
        raise ValueError('An explicit prepared dataset root is required')
    translation_max = kwargs.pop('translation_max', 10.0)
    kwargs.setdefault('max_dist', translation_max)
    module, cls = SUPPORTED[dataset_name]
    return getattr(importlib.import_module(f'zil.data.{module}'), cls)(data_root=data_root, **kwargs)

def run_benchmark(methods, datasets, checkpoint=DEFAULT_MODEL_ID, data_roots=None, output_path=None,
                  max_samples=0, device='cuda:0', append_csv=False, seed=42,
                  deterministic=False):
    if methods != ['zil']:
        raise ValueError('Only --methods zil is supported')
    if data_roots is None:
        data_roots = resolve_data_roots(datasets)
    from zil.wrapper import NetworkWrapper
    from zil.preprocess import adapt_batch
    from zil.config import DEFAULT_CONFIG
    from zil._inference import seed_inference
    checkpoint = str(resolve_checkpoint(checkpoint))
    print(f'Model checkpoint: {checkpoint}')
    bench_config = json.loads(
        (Path(__file__).with_name('configs') / 'benchmark.json').read_text()
    )
    results = defaultdict(lambda: defaultdict(dict))
    for dataset_name in datasets:
        print(f'\nDataset: {dataset_name} | root: {data_roots[dataset_name]}')
        method_name = 'zil'
        method_cfg = {**DEFAULT_CONFIG['preprocessing'], **bench_config['zil']}
        for key, value in DEFAULT_CONFIG['model'].items():
            if key in method_cfg and method_cfg[key] != value:
                raise ValueError(f'Benchmark {key} differs from the checkpoint recipe')
        dataset = create_benchmark_dataset(dataset_name, data_roots[dataset_name],
            frame_mode=method_cfg['frame_mode'], translation_max=10.0)
        seed_inference(seed, deterministic)
        wrapper = NetworkWrapper(
            ckpt_path=checkpoint,
            device=device,
            **DEFAULT_CONFIG['model'],
        )
        seed_inference(seed, deterministic)
        adapt_fn = adapt_batch
        n_total = min(len(dataset), max_samples) if max_samples > 0 else len(dataset)
        all_metrics = defaultdict(list)
        n_samples = 0
        n_errors = 0

        for idx in range(n_total):
            try:
                sample = dataset[idx]
                adapted = adapt_fn(sample, cfg=method_cfg)
                pred = wrapper.predict(adapted)

                # ZIL adapter exports cam->reference as `cam2ref`.
                # Other methods keep historical `lidar2cam` naming.
                gt_key = 'cam2ref'
                if gt_key not in adapted:
                    raise KeyError(
                        f"Adapted sample for method {method_name} missing GT key '{gt_key}'"
                    )
                gt_compare = adapted[gt_key]
                if isinstance(gt_compare, torch.Tensor):
                    gt_compare = gt_compare.cpu().numpy()

                metrics = evaluate_sample(pred, gt_compare)
                for k, v in metrics.items():
                    all_metrics[k].append(v)
                n_samples += 1

                if n_samples % 50 == 0:
                    rte_so_far = np.mean(all_metrics['rte'])
                    rre_so_far = np.mean(all_metrics['rre'])
                    rr_so_far = compute_rr(all_metrics['rte'], all_metrics['rre'])
                    print(f'    [{n_samples}/{n_total}] '
                          f'RTE: {rte_so_far:.3f}m | RRE: {rre_so_far:.2f}° | '
                          f'RR: {rr_so_far:.1f}%')
            except Exception as e:
                n_errors += 1
                if n_errors <= 5:
                    print(f'    [WARN] Sample {idx} failed: {e}')
                continue

        if n_samples > 0:
            rte_arr = np.asarray(all_metrics['rte'])
            rre_arr = np.asarray(all_metrics['rre'])
            rr = compute_rr(rte_arr, rre_arr)
            rr_successes = int(np.count_nonzero(
                (rte_arr < RR_RTE_THRESHOLD_M) &
                (rre_arr < RR_RRE_THRESHOLD_DEG)
            ))

            results[dataset_name][method_name] = {
                'rte_mean': float(rte_arr.mean()),
                'rte_std': float(rte_arr.std()),
                'rte_med': float(np.median(rte_arr)),
                'rre_mean': float(rre_arr.mean()),
                'rre_std': float(rre_arr.std()),
                'rre_med': float(np.median(rre_arr)),
                'rr': rr,
            }

            print(f'    RTE: {rte_arr.mean():.4f} ± {rte_arr.std():.4f}m '
                  f'(med {np.median(rte_arr):.4f}) | '
                  f'RRE: {rre_arr.mean():.2f} ± {rre_arr.std():.2f}° '
                  f'(med {np.median(rre_arr):.2f}) | '
                  f'RR: {rr:.1f}% ({rr_successes}/{len(rte_arr)})')
        else:
            print(f'    [SKIP] No samples evaluated ({n_errors} errors)')

        del wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if output_path:
        _save_csv(results, output_path, append=append_csv)
        Path(output_path).with_suffix('.json').write_text(json.dumps(results, indent=2))
    return results

def _save_csv(results: dict, path: str, append: bool = False):
    """Save results dict to CSV.  If append=True, add rows to existing file."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    import csv
    rows = []
    for dataset, methods in results.items():
        for method, metrics in methods.items():
            rows.append({
                'dataset': dataset,
                'method': method,
                **metrics,
            })
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    write_header = not append or not os.path.exists(path)
    mode = 'a' if append else 'w'
    with open(path, mode, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', choices=['zil'], default='zil')
    p.add_argument('--datasets', default='KITTI', help='Comma-separated supported dataset names')
    model_source = p.add_mutually_exclusive_group()
    model_source.add_argument(
        '--model', default=DEFAULT_MODEL_ID,
        help=f'Hugging Face model ID or local .safetensors file (default: {DEFAULT_MODEL_ID})',
    )
    model_source.add_argument(
        '--checkpoint',
        help='Local .safetensors file (legacy alias; use --model for new commands)',
    )
    p.add_argument('--data-root', help='Override the prepared root for one dataset')
    p.add_argument('--data-roots', help='Optional path mapping JSON; otherwise use ./data/<processed-directory>')
    p.add_argument('--output', default='results/benchmark.csv')
    p.add_argument('--max-samples', type=int, default=0, help='0 means all; use 1 for a smoke test')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--append', action='store_true')
    p.add_argument('--deterministic', action='store_true')
    a = p.parse_args()
    datasets = [name.strip() for name in a.datasets.split(',')]
    try:
        roots = resolve_data_roots(datasets, a.data_root, a.data_roots)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    torch.set_num_threads(4)
    run_benchmark(
        ['zil'], datasets, a.checkpoint or a.model, roots, a.output,
        max_samples=a.max_samples, device=a.device, append_csv=a.append,
        seed=a.seed, deterministic=a.deterministic,
    )

if __name__ == '__main__':
    main()
