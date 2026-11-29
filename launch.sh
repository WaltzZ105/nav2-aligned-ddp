#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${NAV2_PYTHON:-python}"
export PYTHONPATH="$root/src:$root/vendor${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
operation="${1:-}"
if [[ -n "$operation" ]]; then shift; fi

case "$operation" in
  prepare)
    exec "$python_bin" "$root/src/prepare.py" "$@"
    ;;
  preflight|train)
    exec "$python_bin" -m torch.distributed.run --standalone \
      --nproc-per-node "${NPROC_PER_NODE:-4}" "$root/src/train.py" --mode "$operation" "$@"
    ;;
  *)
    echo "Usage: bash launch.sh {prepare|preflight|train} [options]" >&2
    exit 2
    ;;
esac
