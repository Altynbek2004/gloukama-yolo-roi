#!/bin/bash
# Phase 3 batch: extra seeds + ResNet50 at 384px (plain preprocessing).
# Run with:  caffeinate -i bash scripts/run_phase3.sh
cd "$(dirname "$0")/.."
export NO_ALBUMENTATIONS_UPDATE=1
PY=.venv/bin/python

for cfg in "efficientnet_b0 1" "efficientnet_b0 2" "resnet50 42"; do
  set -- $cfg
  RUN="$1_s384_seed$2"
  if [ -f "outputs/runs/$RUN/eval.csv" ]; then echo "skip $RUN (done)"; continue; fi
  echo "=== training $RUN ==="
  $PY -m src.models.train --model $1 --size 384 --batch 16 --seed $2 --patience 5 --epochs 25 2>&1 \
    | tr '\r' '\n' | grep -E '^(ep[0-9]+ loss|best|early)'
  $PY -m src.models.evaluate --run $RUN 2>&1 | grep -v -i warn | tail -8
done
echo "ALL DONE"
