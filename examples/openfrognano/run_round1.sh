#!/usr/bin/env bash
# OpenFrogNano Loop RL — Round 1 (64K context, 75 turns)
# Initializes from the Round 0 HF checkpoint on Round 1 online difficulty-calibrated tasks.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Round 0 exported HF checkpoint}"
TRAIN_DATASET="${TRAIN_DATASET:?Set TRAIN_DATASET to your Round 1 TaskPilot parquet/jsonl dataset}"
OUT_DIR="${OUT_DIR:-./runs/openfrognano-round1}"
MAX_STEPS="${MAX_STEPS:-200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec env \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_DATASET="${TRAIN_DATASET}" \
  OUT_DIR="${OUT_DIR}" \
  MAX_STEPS="${MAX_STEPS}" \
  "${SCRIPT_DIR}/run_round0.sh" "$@"
