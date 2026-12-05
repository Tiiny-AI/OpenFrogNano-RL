#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Single-node terminal-task RL through the local Hermes trajectory server.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the policy checkpoint.}"
TRAIN_DATASET="${TRAIN_DATASET:?Set TRAIN_DATASET to JSONL with prompt and task columns.}"
HERMES_TRAJECTORY_SERVER_URL="${HERMES_TRAJECTORY_SERVER_URL:-http://127.0.0.1:8765}"
SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/hermes-terminal-rl}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
ACTOR_GPUS="${ACTOR_GPUS:-4}"
VLLM_TP="${VLLM_TP:-4}"
MAX_LEN="${MAX_LEN:-16384}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_SAMPLES="${MAX_SAMPLES:-1}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-2}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}"

[[ -e "$MODEL_PATH" ]] || { echo "MODEL_PATH not found: $MODEL_PATH" >&2; exit 1; }
[[ -f "$TRAIN_DATASET" ]] || { echo "TRAIN_DATASET not found: $TRAIN_DATASET" >&2; exit 1; }
curl -fsS "$HERMES_TRAJECTORY_SERVER_URL/health" >/dev/null || {
  echo "Hermes server is unavailable at $HERMES_TRAJECTORY_SERVER_URL" >&2
  exit 1
}

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export RAY_USAGE_STATS_ENABLED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HERMES_TRAJECTORY_SERVER_URL
export HERMES_TRAJECTORY_MAX_TURNS="${HERMES_TRAJECTORY_MAX_TURNS:-8}"

if ! ray status >/dev/null 2>&1; then
  ray start --head --num-gpus="$GPUS_PER_NODE" --disable-usage-stats >/dev/null
  STARTED_RAY=1
else
  STARTED_RAY=0
fi
trap '[[ "$STARTED_RAY" == 1 ]] && ray stop --force >/dev/null 2>&1 || true' EXIT

cd "$REPO_ROOT"
python3 -u -m molt.cli.train_rl_ray \
  --actor.model_name_or_path "$MODEL_PATH" \
  --data.prompt_dataset "$TRAIN_DATASET" \
  --data.input_key prompt \
  --data.label_key task \
  --data.apply_chat_template \
  --data.max_samples "$MAX_SAMPLES" \
  --data.max_len "$MAX_LEN" \
  --rollout.batch_size "$ROLLOUT_BATCH_SIZE" \
  --rollout.vllm_generate_batch_size "$ROLLOUT_BATCH_SIZE" \
  --rollout.micro_batch_size 1 \
  --rollout.n_samples_per_prompt "$N_SAMPLES_PER_PROMPT" \
  --rollout.max_new_tokens "$MAX_NEW_TOKENS" \
  --rollout.temperature 1.0 \
  --rollout.top_p 1.0 \
  --train.batch_size "$TRAIN_BATCH_SIZE" \
  --train.micro_batch_size 1 \
  --train.max_epochs 1 \
  --train.num_episodes 1 \
  --train.async_queue_size 1 \
  --train.force_on_policy \
  --train.force_sync_mode \
  --actor.num_nodes 1 \
  --actor.num_gpus_per_node "$ACTOR_GPUS" \
  --vllm.num_engines 1 \
  --vllm.tensor_parallel_size "$VLLM_TP" \
  --vllm.sync_backend nccl \
  --vllm.gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}" \
  --vllm.distributed_executor_backend mp \
  --vllm.enforce_eager \
  --fsdp.param_dtype bf16 \
  --fsdp.master_param_dtype bf16 \
  --fsdp.attn_implementation sdpa \
  --fsdp.tp_size 1 \
  --fsdp.cp_size "${FSDP_CP_SIZE:-1}" \
  --fsdp.ep_size "${FSDP_EP_SIZE:-1}" \
  --fsdp.offload none \
  --actor.gradient_checkpoint full \
  --actor.optim adam \
  --actor.adam.lr "${ACTOR_LR:-1e-6}" \
  --actor.eps_clip_low_high 0.2 0.27 \
  --actor.dual_clip 10.0 \
  --algo.advantage.estimator grpo \
  --algo.kl.init_coef 0 \
  --reward.clip_range 0 1 \
  --train.agent_path "$REPO_ROOT/examples/python/agents/hermes_trajectory.py" \
  --ckpt.output_dir "$SAVE_ROOT/hf" \
  --ckpt.path "$SAVE_ROOT/state" \
  --ckpt.disable_final_save \
  --logger.logging_steps 1 \
  --logger.wandb.project "${WANDB_PROJECT:-molt_hermes_terminal}" \
  --logger.wandb.run_name "${WANDB_RUN_NAME:-hermes_terminal_rl_$$}"
