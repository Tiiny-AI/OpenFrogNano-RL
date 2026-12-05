#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Single-node Qwen3.5-9B GRPO: one TP=4 actor + one TP=4 rollout engine.
# Rewards only the generated thinking length; dataset labels are ignored.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Qwen3.5-9B checkpoint.}"
TRAIN_DATASET="${TRAIN_DATASET:?Set TRAIN_DATASET to the training parquet.}"
EVAL_DATASET="${EVAL_DATASET:?Set EVAL_DATASET to the validation parquet.}"
RUN_PHASE="${RUN_PHASE:-smoke}"

test -e "$MODEL_PATH" || { echo "MODEL_PATH not found: $MODEL_PATH"; exit 1; }
test -f "$TRAIN_DATASET" || { echo "TRAIN_DATASET not found: $TRAIN_DATASET"; exit 1; }
test -f "$EVAL_DATASET" || { echo "EVAL_DATASET not found: $EVAL_DATASET"; exit 1; }

case "$RUN_PHASE" in
  smoke)
    MAX_SAMPLES=3
    ROLLOUT_BATCH_SIZE=3
    ROLLOUT_GENERATE_BATCH_SIZE=12
    TRAIN_BATCH_SIZE=12
    ASYNC_QUEUE_SIZE=1
    SAVE_STEPS=1
    EVAL_ARGS=()
    PHASE_ARGS=(--train.force_on_policy --train.force_sync_mode --ckpt.disable_final_save)
    ;;
  train500)
    MAX_SAMPLES=1500
    ROLLOUT_BATCH_SIZE=3
    ROLLOUT_GENERATE_BATCH_SIZE=12
    TRAIN_BATCH_SIZE=12
    ASYNC_QUEUE_SIZE=1
    SAVE_STEPS=25
    EVAL_ARGS=(--eval.dataset "$EVAL_DATASET" --eval.max_samples 8 --eval.steps 25 --eval.eval_at_start)
    PHASE_ARGS=(--train.force_on_policy --train.force_sync_mode)
    ;;
  *)
    echo "RUN_PHASE must be smoke or train500, got: $RUN_PHASE"
    exit 1
    ;;
esac

SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/qwen3_5_9b-thinking-length-grpo/$RUN_PHASE}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
ACTOR_GPUS="${ACTOR_GPUS:-4}"
VLLM_TP="${VLLM_TP:-4}"
ROLLOUT_MAX_NEW_TOKENS="${ROLLOUT_MAX_NEW_TOKENS:-13000}"
if (( ROLLOUT_MAX_NEW_TOKENS <= 3000 || ROLLOUT_MAX_NEW_TOKENS > 13000 )); then
  echo "ROLLOUT_MAX_NEW_TOKENS must be in [3001, 13000], got: $ROLLOUT_MAX_NEW_TOKENS"
  exit 1
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export RAY_USAGE_STATS_ENABLED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Reshard after every microbatch; deferred FSDP resharding retains full parameters
# across the long on-policy accumulation window and can exhaust memory at 13K.
export MOLT_DEFER_GRAD_SYNC="${MOLT_DEFER_GRAD_SYNC:-0}"
export MAX_AGENT_TURNS=1
export WANDB_MODE="${WANDB_MODE:-offline}"

if ! ray status >/dev/null 2>&1; then
  ray start --head --num-gpus="$GPUS_PER_NODE" --disable-usage-stats >/dev/null
  STARTED_RAY=1
else
  STARTED_RAY=0
fi
trap '[ "$STARTED_RAY" = "1" ] && ray stop --force >/dev/null 2>&1 || true' EXIT

cd "$REPO_ROOT"
python3 -u -m molt.cli.train_rl_ray \
  --actor.model_name_or_path "$MODEL_PATH" \
  --data.prompt_dataset "$TRAIN_DATASET" \
  --data.input_key prompt \
  --data.apply_chat_template \
  --data.max_samples "$MAX_SAMPLES" \
  --data.max_len 17506 \
  --rollout.batch_size "$ROLLOUT_BATCH_SIZE" \
  --rollout.vllm_generate_batch_size "$ROLLOUT_GENERATE_BATCH_SIZE" \
  --rollout.micro_batch_size 1 \
  --rollout.n_samples_per_prompt 4 \
  --rollout.max_new_tokens "$ROLLOUT_MAX_NEW_TOKENS" \
  --rollout.temperature 1.0 \
  --rollout.top_p 1.0 \
  --train.batch_size "$TRAIN_BATCH_SIZE" \
  --train.micro_batch_size 1 \
  --train.max_epochs 1 \
  --train.num_episodes 1 \
  --train.async_queue_size "$ASYNC_QUEUE_SIZE" \
  --actor.num_nodes 1 \
  --actor.num_gpus_per_node "$ACTOR_GPUS" \
  --vllm.num_engines 1 \
  --vllm.tensor_parallel_size "$VLLM_TP" \
  --vllm.sync_backend nccl \
  --vllm.gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}" \
  --vllm.distributed_executor_backend mp \
  --vllm.gdn_prefill_backend "${VLLM_GDN_PREFILL_BACKEND:-triton}" \
  --vllm.mamba_ssm_cache_dtype float32 \
  --vllm.enforce_eager \
  --fsdp.param_dtype bf16 \
  --fsdp.master_param_dtype "${FSDP_MASTER_PARAM_DTYPE:-bf16}" \
  --fsdp.attn_implementation "${FSDP_ATTN_IMPLEMENTATION:-sdpa}" \
  --fsdp.tp_size "${FSDP_TP_SIZE:-4}" \
  --fsdp.ep_size 1 \
  --fsdp.cp_size 1 \
  --fsdp.offload "${FSDP_OFFLOAD:-none}" \
  --actor.gradient_checkpoint "${ACTOR_GRADIENT_CHECKPOINT:-full}" \
  --actor.freeze_visual_encoder \
  --actor.optim adam \
  --actor.adam.lr 1e-6 \
  --actor.eps_clip_low_high 0.2 0.27 \
  --actor.dual_clip 10.0 \
  --algo.advantage.estimator grpo \
  --algo.advantage.is_correction_level geo \
  --algo.advantage.is_correction_threshold 0.99 1.01 \
  --algo.kl.estimator k1 \
  --algo.kl.init_coef 0 \
  --reward.clip_range -10 10 \
  --train.agent_path "$REPO_ROOT/examples/python/agents/qwen3_5_thinking_length.py" \
  --ckpt.output_dir "$SAVE_ROOT/hf" \
  --ckpt.path "$SAVE_ROOT/state" \
  --ckpt.save_steps "$SAVE_STEPS" \
  --ckpt.max_num 2 \
  --logger.logging_steps 1 \
  --logger.wandb.project "${WANDB_PROJECT:-molt_thinking_length_grpo}" \
  --logger.wandb.run_name "${WANDB_RUN_NAME:-qwen3_5_9b_thinking_length_${RUN_PHASE}_$$}" \
  "${EVAL_ARGS[@]}" \
  "${PHASE_ARGS[@]}"
