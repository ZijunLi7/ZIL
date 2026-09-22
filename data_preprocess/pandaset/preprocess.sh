#!/usr/bin/env bash
# Prepare and verify PandaSet using the shared environment, then run the ZIL benchmark.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf 'Usage: bash data_preprocess/pandaset/preprocess.sh [--workers N] [--revalidate-inputs] [--repair]\n'
  printf 'Prepares PandaSet in the existing preprocess environment, then evaluates it in ZIL.\n'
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
    --revalidate-inputs|--repair)
      preprocess_args+=("$1")
      shift
      ;;
    *) printf 'Unknown option: %s. Use --help for usage.\n' "$1" >&2; exit 2 ;;
  esac
done
command -v conda >/dev/null 2>&1 || { printf 'Install Miniconda or Anaconda and make conda available first.\n' >&2; exit 1; }
# Some third-party Conda activation hooks read optional variables without defaults.
# Temporarily disable nounset only while Conda initializes or activates an environment.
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
for sequence in 011 030 043 084 090 109 115 122 124; do
  [[ -d "$script_dir/raw/$sequence" ]] || { printf 'Missing raw sequence: %s/raw/%s\nSee data_preprocess/pandaset/README.md.\n' "$script_dir" "$sequence" >&2; exit 1; }
done

export PYTHONDONTWRITEBYTECODE=1
if ! activate_conda_env preprocess; then
  printf 'Conda environment preprocess is unavailable. Run: bash data_preprocess/install.sh\n' >&2
  exit 1
fi
python -m pip check
python "$script_dir/preprocess.py" preprocess "${preprocess_args[@]}"
python "$script_dir/preprocess.py" verify

if ! activate_conda_env ZIL; then
  printf 'Conda environment ZIL is unavailable. Follow the root README installation instructions.\n' >&2
  exit 1
fi
python benchmark_eval.py \
  --datasets PandaSet
