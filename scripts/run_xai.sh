#!/bin/bash
# Phase 5 batch: XAI localisation + faithfulness for both architectures.
# Run with:  caffeinate -i bash scripts/run_xai.sh
cd "$(dirname "$0")/.."
export NO_ALBUMENTATIONS_UPDATE=1
PY=.venv/bin/python

for RUN in efficientnet_b0_s384_seed42 resnet50_s384_seed42; do
  echo "=== XAI eval $RUN ==="
  $PY -m src.xai.evaluate_xai --run $RUN --n 40 2>&1 | tr '\r' '\n' | grep -E '^(saved|skip|DONE|Traceback|\w*Error)'
  $PY -m src.xai.analyze --run $RUN 2>&1 | grep -v -i -E 'warn|fetch_version|data = '
done
echo "ALL DONE"
