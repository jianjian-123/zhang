#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

checkpoint=${1:-results/best_saved.pt}
if [[ -z ${1:-} && ! -f $checkpoint && -f results/best.pt ]]; then
    checkpoint=results/best.pt
fi
config=${2:-configs/default.yaml}
device=${3:-cuda}
output=${4:-results/evaluation_$(date +%Y%m%d_%H%M%S)/test}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
"${PYTHON:-python}" -m scripts.evaluate --checkpoint "$checkpoint" --config "$config" \
    --split test --seed 17 --knowledge-mode correct --device "$device" \
    --num-workers 4 --output-dir "$output"
"${PYTHON:-python}" -m utils.metrics "$output/metrics.json"
