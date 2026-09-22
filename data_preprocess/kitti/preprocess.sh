#!/usr/bin/env bash
# Preprocess KITTI odometry sequences 09/10, verify them, and run the ZIL benchmark.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf 'Usage: bash data_preprocess/kitti/preprocess.sh [--workers N] [--repair]\n'
  exit 0
fi
preprocess_args=()
while (( $# )); do
  case "$1" in
    --workers)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { printf 'Expected --workers followed by a positive integer.\n' >&2; exit 2; }
      preprocess_args+=("$1" "$2")
      shift 2
      ;;
    --repair) preprocess_args+=("$1"); shift ;;
    *) printf 'Unknown option: %s. Use --help for usage.\n' "$1" >&2; exit 2 ;;
  esac
done
command -v conda >/dev/null 2>&1 || { printf 'Install Miniconda or Anaconda first.\n' >&2; exit 1; }
set +u
eval "$(conda shell.bash hook)"
set -u
activate_conda_env() {
  local activation_status=0
  set +u
  conda activate "$1" || activation_status=$?
  set -u
  return "$activation_status"
}

cd "$repo_root"
for sequence in 09 10; do
  [[ -d "$script_dir/raw/dataset/sequences/$sequence/velodyne" ]] || {
    printf 'Missing KITTI sequence: %s/raw/dataset/sequences/%s\nSee data_preprocess/kitti/README.md.\n' "$script_dir" "$sequence" >&2
    exit 1
  }
done
if ! activate_conda_env preprocess; then
  printf 'Conda environment preprocess is unavailable. Run: bash data_preprocess/install.sh\n' >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
python -m pip check
python "$script_dir/preprocess.py" preprocess "${preprocess_args[@]}"
python "$script_dir/preprocess.py" verify

if ! activate_conda_env ZIL; then
  printf 'Conda environment ZIL is unavailable. Follow the root README installation instructions.\n' >&2
  exit 1
fi
python benchmark_eval.py \
  --datasets KITTI
