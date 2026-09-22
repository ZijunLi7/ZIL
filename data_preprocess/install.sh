#!/usr/bin/env bash
# Create or update the shared CPU environment used by dataset preprocessors.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf 'Usage: bash data_preprocess/install.sh\n'
  printf 'Creates or updates the shared Conda environment named preprocess.\n'
  exit 0
fi
(( $# == 0 )) || { printf 'Unknown option: %s\n' "$1" >&2; exit 2; }
command -v conda >/dev/null 2>&1 || {
  printf 'Install Miniconda or Anaconda and make conda available first.\n' >&2
  exit 1
}

if conda run --name preprocess python -c 'import sys' >/dev/null 2>&1; then
  conda env update --name preprocess --file "$script_dir/environment.yml"
else
  conda env create --name preprocess --file "$script_dir/environment.yml"
fi
# KITTI-360 enables its LiDAR motion-compensation extension only when this
# variable is present during installation.
env CYTHONIZE_EVAL=1 conda run --no-capture-output --name preprocess \
  python -m pip install --force-reinstall --no-deps --no-build-isolation \
  'kitti360Scripts @ git+https://github.com/autonomousvision/kitti360Scripts.git@32f6d64eef27c32b52c542b4e95be8af9c9c6444'
conda run --no-capture-output --name preprocess python -m pip check
conda run --no-capture-output --name preprocess python -c \
  'import pykitti, nuscenes; from kitti360scripts.helpers import curlVelodyneData'
