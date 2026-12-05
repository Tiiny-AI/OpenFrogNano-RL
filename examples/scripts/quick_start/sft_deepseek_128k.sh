#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# DeepSeek math + Pro-Agent SFT at 128K with CP4.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the target SFT model.}"
MATH_DATASET="${MATH_DATASET:?Set MATH_DATASET to Deepseek-V4/train.jsonl.}"
AGENT_DATASET_DIR="${AGENT_DATASET_DIR:?Set AGENT_DATASET_DIR to DeepSeek-v4-Pro-Agent.}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MAX_LEN="${MAX_LEN:-131072}"
PREPARED_DATASET="${PREPARED_DATASET:-$REPO_ROOT/outputs/deepseek-v4-sft-128k/train.jsonl}"
SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/deepseek-v4-sft-128k/run}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-4}"
EP_SIZE="${EP_SIZE:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-1000000}"
FILTER_IMAGES="${FILTER_IMAGES:-0}"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ ! -f "$PREPARED_DATASET" ]; then
  mkdir -p "$(dirname "$PREPARED_DATASET")"
  PREPARE_ARGS=(
    --math-dataset "$MATH_DATASET"
    --agent-dir "$AGENT_DATASET_DIR"
    --tokenizer "$MODEL_PATH"
    --output "$PREPARED_DATASET"
    --max-length "$MAX_LEN"
  )
  if [ "$FILTER_IMAGES" = "1" ]; then
    PREPARE_ARGS+=(--filter-images)
  elif [ "${DROP_IMAGES:-0}" = "1" ]; then
    PREPARE_ARGS+=(--drop-images)
  fi
  cd "$REPO_ROOT"
  "$PYTHON_BIN" examples/python/utils/prepare_deepseek_sft.py "${PREPARE_ARGS[@]}"
fi

test -f "$PREPARED_DATASET" || { echo "Prepared dataset not found: $PREPARED_DATASET" >&2; exit 1; }
mkdir -p "$SAVE_ROOT"

MODEL_ARGS=()
IMAGE_ARGS=(--data.image_key images)
if [ "$FILTER_IMAGES" = "1" ] || [ "${DROP_IMAGES:-0}" = "1" ]; then
  IMAGE_ARGS=()
fi
if [ "${FREEZE_VISUAL_ENCODER:-1}" = "1" ]; then
  MODEL_ARGS+=(--model.freeze_visual_encoder)
fi
CKPT_ARGS=()
if [ "${DISABLE_FINAL_SAVE:-0}" = "1" ]; then
  CKPT_ARGS+=(--ckpt.disable_final_save)
fi

cd "$REPO_ROOT"
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$GPUS_PER_NODE" -m molt.cli.train_sft \
  --data.max_len "$MAX_LEN" \
  --data.strict_max_len \
  --data.dataset "$PREPARED_DATASET" \
  --data.input_key messages \
  --data.input_is_json \
  --data.images_are_json \
  "${IMAGE_ARGS[@]}" \
  --data.max_samples "$MAX_SAMPLES" \
  --model.model_name_or_path "$MODEL_PATH" \
  "${MODEL_ARGS[@]}" \
  --ckpt.output_dir "$SAVE_ROOT/hf" \
  --ckpt.path "$SAVE_ROOT/state" \
  --ckpt.save_steps "${SAVE_STEPS:-100}" \
  "${CKPT_ARGS[@]}" \
  --logger.logging_steps 1 \
  --train.max_epochs "${MAX_EPOCHS:-1}" \
  --train.batch_size "$TRAIN_BATCH_SIZE" \
  --train.micro_batch_size "$MICRO_BATCH_SIZE" \
  --fsdp.param_dtype bf16 \
  --fsdp.master_param_dtype "${MASTER_PARAM_DTYPE:-bf16}" \
  --fsdp.attn_implementation "${FSDP_ATTN_IMPLEMENTATION:-sdpa}" \
  --fsdp.tp_size "$TP_SIZE" \
  --fsdp.cp_size "$CP_SIZE" \
  --fsdp.ep_size "$EP_SIZE" \
  --model.gradient_checkpoint full \
  --adam.lr "${LR:-1e-6}" \
  --logger.wandb.project "${WANDB_PROJECT:-molt_deepseek_sft_128k}" \
  --logger.wandb.run_name "${WANDB_RUN_NAME:-deepseek_sft_128k_cp4_$$}"
