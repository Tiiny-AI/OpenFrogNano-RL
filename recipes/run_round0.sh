#!/usr/bin/env bash
# OpenFrogNano Loop RL — Round 0 (64K context, 75 turns)
# Starts from Qwen/Qwen3.5-4B on curated seed SWE tasks using Binary-TV DPPO.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
TRAIN_DATASET="${TRAIN_DATASET:?Set TRAIN_DATASET to your Round 0 parquet/jsonl prompt dataset}"
EVAL_DATASET="${EVAL_DATASET:-}"
OUT_DIR="${OUT_DIR:-./runs/openfrognano-round0}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
AGENT_PATH="${AGENT_PATH:-$REPO_ROOT/molt/agents/hermes_swe_rebench.py}"

# Cluster layout defaults (adjust to your Ray cluster; e.g. 1 training node + 3 rollout nodes):
#   Training: 8 GPUs, all in one FSDP2 data-parallel shard group (CP=1)
#   Rollout:  12 vLLM engines x TP=2 = 24 GPUs
ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-1}"
ACTOR_GPUS_PER_NODE="${ACTOR_GPUS_PER_NODE:-8}"
VLLM_NUM_ENGINES="${VLLM_NUM_ENGINES:-12}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}"
FSDP_CP_SIZE="${FSDP_CP_SIZE:-1}"
MAX_STEPS="${MAX_STEPS:-100}"

export HERMES_TRAJECTORY_MAX_TURNS="${HERMES_TRAJECTORY_MAX_TURNS:-75}"

EVAL_EXECUTION="${EVAL_EXECUTION:-async}"
EVAL_ARGS=()
case "$EVAL_EXECUTION" in
  async|sync)
    : "${EVAL_DATASET:?Set EVAL_DATASET for evaluation, or set EVAL_EXECUTION=off}"
    EVAL_ARGS=(--eval.execution "$EVAL_EXECUTION" --eval.dataset "$EVAL_DATASET"
      --eval.steps 10 --eval.temperature 0.6 --eval.eval_at_start --eval.pass_k 3 --eval.avg_k 3
      --eval.max_len 131072 --eval.max_turns 150 --eval.presence_penalty 0.0)
    if [[ "$EVAL_EXECUTION" == async ]]; then
      EVAL_ARGS+=(--eval.async_dir "$OUT_DIR/async-eval" --train.colocate_fsdp_models
        --ray.fsdp_resource_name "${FSDP_RESOURCE_NAME:-${MOLT_RAY_FSDP_RESOURCE:-frognano_fsdp}}"
        --ray.vllm_resource_name "${VLLM_RESOURCE_NAME:-${MOLT_RAY_VLLM_RESOURCE:-frognano_rollout}}")
      if [[ -n "${ASYNC_EVAL_WORKER_CONFIG:-}" ]]; then
        EVAL_ARGS+=(--eval.async_worker_config "$ASYNC_EVAL_WORKER_CONFIG")
      else
        EVAL_ARGS+=(--eval.async_worker_resource "${EVAL_RESOURCE_NAME:-frognano_eval}")
      fi
    else
      EVAL_ARGS+=(--eval.eval_at_end)
    fi
    ;;
  off) ;;
  *) echo "EVAL_EXECUTION must be async, sync or off" >&2; exit 2 ;;
esac

"${PYTHON:-python}" -u -m molt.cli.train_rl_ray --parallel-startup \
  --actor.model_name_or_path "${MODEL_PATH}" \
  --actor.num_nodes "${ACTOR_NUM_NODES}" \
  --actor.num_gpus_per_node "${ACTOR_GPUS_PER_NODE}" \
  --actor.gradient_checkpoint full \
  --actor.loss_mode dppo \
  --actor.dppo.delta 0.2 \
  --actor.dppo.clip_ratio_c 3.0 \
  --actor.optim adam \
  --actor.adam.lr 1e-6 \
  --actor.lr_scheduler constant \
  --actor.lr_warmup_ratio 0 \
  --actor.max_norm 1.0 \
  --algo.frognano.enable \
  --algo.frognano.zero_reward_on_truncation \
  --algo.advantage.estimator grpo \
  --algo.advantage.grpo_epsilon 1e-6 \
  --algo.advantage.is_correction_level off \
  --algo.kl.init_coef 0 \
  --data.prompt_dataset "${TRAIN_DATASET}" \
  --data.input_key prompt \
  --data.label_key task \
  --data.apply_chat_template \
  --data.max_len 65536 \
  --fsdp.tp_size 1 \
  --fsdp.cp_size "${FSDP_CP_SIZE}" \
  --fsdp.ep_size 1 \
  --fsdp.attn_implementation "${FSDP_ATTN_IMPLEMENTATION:-te}" \
  --fsdp.param_dtype bf16 \
  --fsdp.master_param_dtype fp32 \
  --fsdp.reduce_dtype fp32 \
  --fsdp.adam_state_dtype fp32 \
  --fsdp.offload none \
  --rollout.batch_size 32 \
  --rollout.n_samples_per_prompt 8 \
  --rollout.temperature 1.0 \
  --rollout.max_new_tokens 8192 \
  --rollout.top_p 1.0 \
  --rollout.presence_penalty 0.0 \
  --vllm.num_engines "${VLLM_NUM_ENGINES}" \
  --vllm.tensor_parallel_size "${VLLM_TP_SIZE}" \
  --vllm.enable_prefix_caching \
  --train.agent_path "${AGENT_PATH}" \
  --train.force_on_policy \
  --train.partial_rollout_enable \
  --train.max_epochs 1 \
  --train.continuous_prompt_stream \
  --train.max_steps "${MAX_STEPS}" \
  --ckpt.path "${OUT_DIR}/state" \
  --ckpt.output_dir "${OUT_DIR}/hf" \
  --ckpt.save_steps 20 \
  --ckpt.hf_save_steps 20 \
  "${EVAL_ARGS[@]}" \
  "$@"
