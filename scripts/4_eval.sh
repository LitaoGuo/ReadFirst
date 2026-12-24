#!/usr/bin/env bash
# Answer a benchmark with the deployed cascade: read the transcript whole
# where it fits, otherwise the reading loop, and look only on doubt.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
DATASET=${1:-}
if [ -z "$DATASET" ]; then
  echo "usage: $0 <egolife|videomme_long|ego_r1|hippovlog|lvbench> [--workers N]"
  echo "  LLM_BACKEND=gpt|minimax selects the reasoning model"
  exit 1
fi
shift || true

$PY eval/run_cascade.py \
    --config "${CONFIG:-config/benchmarks.json}" \
    --dataset "$DATASET" \
    "$@"
