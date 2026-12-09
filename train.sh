#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if (( $# > 1 )); then
    printf 'Usage: %s [cuda|cpu]\n' "$0" >&2
    exit 2
fi
device=${1:-cuda}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export MPLCONFIGDIR=${MPLCONFIGDIR:-results/.matplotlib}
run="train_$(date +%Y%m%d_%H%M%S)"
exec "${PYTHON:-python}" -u -m scripts.train --config configs/default.yaml \
    --run-name "$run" --device "$device" --final-evaluation
