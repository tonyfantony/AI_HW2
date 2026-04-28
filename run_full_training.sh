#!/usr/bin/env bash
set -euo pipefail

RESULTS_DIR="${RESULTS_DIR:-results/full}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/full}"
DEVICE="${DEVICE:-mps}"
BATCH_SIZE="${BATCH_SIZE:-64}"

mkdir -p "$RESULTS_DIR" "$CHECKPOINT_DIR" logs

.venv/bin/python train_simclr.py \
  --epochs 200 \
  --batch-size "$BATCH_SIZE" \
  --results-dir "$RESULTS_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --device "$DEVICE"

.venv/bin/python linear_probe.py \
  --epochs 100 \
  --batch-size "$BATCH_SIZE" \
  --results-dir "$RESULTS_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --checkpoint "$CHECKPOINT_DIR/simclr_final.pt" \
  --device "$DEVICE"

.venv/bin/python train_supervised.py \
  --epochs 100 \
  --batch-size "$BATCH_SIZE" \
  --results-dir "$RESULTS_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --device "$DEVICE"

.venv/bin/python plot_results.py --results-dir "$RESULTS_DIR"
