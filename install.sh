#!/usr/bin/env bash
# Create or update the ZIL environment.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf 'Usage: bash install.sh\n'
  printf 'Creates or updates the Conda environment named ZIL.\n'
  exit 0
fi
(( $# == 0 )) || { printf 'Unknown option: %s\n' "$1" >&2; exit 2; }
command -v conda >/dev/null 2>&1 || {
  printf 'Install Miniconda or Anaconda and make conda available first.\n' >&2
  exit 1
}

if ! conda run --name ZIL python -c 'import sys' >/dev/null 2>&1; then
  conda create --name ZIL python=3.12.12 pip -y
fi

cd "$script_dir"
conda run --no-capture-output --name ZIL python -m pip install \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
conda run --no-capture-output --name ZIL python -m pip install \
  packaging==26.0 ninja==1.13.0 wheel==0.45.1 setuptools==69.5.1
conda run --no-capture-output --name ZIL python -m pip install \
  --no-build-isolation --requirement requirements.txt
conda run --no-capture-output --name ZIL python -m pip install \
  --no-deps --no-build-isolation --editable .
conda run --no-capture-output --name ZIL python -m pip check
conda run --no-capture-output --name ZIL python -c \
  'import flash_attn, spconv.pytorch, torch, zil; print("ZIL installation passed")'
