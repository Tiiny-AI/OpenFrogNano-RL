#!/usr/bin/env bash
# OpenFrogNano Loop RL — Round 2 (96K context, 150 turns)
# Initializes from the Round 1 HF checkpoint on Round 2 harder online tasks with extended horizon.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Round 1 exported HF checkpoint}"
TRAIN_DATASET="${TRAIN_DATASET:?Set TRAIN_DATASET to your Round 2 TaskPilot parquet/jsonl dataset}"
OUT_DIR="${OUT_DIR:-./runs/openfrognano-round2}"
FSDP_CP_SIZE="${FSDP_CP_SIZE:-1}"
OFFLOAD_ARGS=()
if [[ "$FSDP_CP_SIZE" == 1 ]]; then
  OFFLOAD_ARGS+=(--fsdp.activation_offload)
fi
MAX_STEPS="${MAX_STEPS:-70}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec env \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_DATASET="${TRAIN_DATASET}" \
  OUT_DIR="${OUT_DIR}" \
  HERMES_TRAJECTORY_MAX_TURNS="${HERMES_TRAJECTORY_MAX_TURNS:-150}" \
  FSDP_CP_SIZE="${FSDP_CP_SIZE}" \
  MAX_STEPS="${MAX_STEPS}" \
  "${SCRIPT_DIR}/run_round0.sh" \
  "${OFFLOAD_ARGS[@]}" \
  --data.max_len 98304 \
  "$@"
