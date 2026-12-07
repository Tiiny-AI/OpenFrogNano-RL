# OpenFrogNano 3-Round Loop RL Recipes

This directory provides launch recipes for **OpenFrogNano-4B** (from `Qwen/Qwen3.5-4B`) across three Loop RL rounds.

## Schedule Overview

| Round | Starting Checkpoint | Training Tasks | Context (`max_len`) | Max Turns | Optimizer Steps | FSDP CP | Loss & Hyperparameters |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Round 0** | `Qwen/Qwen3.5-4B` | 194 TaskPilot tasks (`round0`) | 65,536 (64K) | 75 | 100 | 1 | Binary-TV DPPO ($\delta=0.2, C=3.0$), GRPO, $B=32 \times 8$, `lr=1e-6`, `presence_penalty=0.0`, strict `0.0` truncation reward |
| **Round 1** | `Tiiny/OpenFrogNano-4B-Round0` | 300 Round 1 TaskPilot tasks (calibrated on Round 0 policy) | 65,536 (64K) | 75 | 200 | 1 | Same |
| **Round 2** | `Tiiny/OpenFrogNano-4B-Round1` | 300 Round 2 TaskPilot tasks (calibrated on Round 1 policy) | 98,304 (96K) | 150 | 70 | 1 | Same, with activation offload |

All three rounds use full activation checkpointing and shard training across the full FSDP2 data-parallel group with TP, CP, EP and PP set to 1. Round 2 additionally offloads saved decoder inputs to host memory. The implementation ships with Molt and uses the pinned NeMo AutoModel dependency. Set `FSDP_CP_SIZE=4` to run the previous context-parallel layout with offload disabled.

## Required External Services

Multi-turn coding rollouts (`molt/agents/hermes_swe_rebench.py`) interact with containerized repository sandboxes and scoring endpoints over HTTP:

- `HERMES_TRAIN_SERVER_URL`: Hermes trajectory execution server for training tasks.
- `HERMES_EVAL_SERVER_URL`: Hermes trajectory execution server for SWE-bench Verified evaluation.
- `SYNTHESISED_TASKS_ROOT`: Local/shared directory containing TaskPilot-synthesized task packages.
- `SYNTHESISED_GRADER_URL`: HTTP grading service for TaskPilot tasks (served by `openfrognano-swe-grader[server]`).
- `SWE_REWARD_SERVER_URL` / `SWE_TRAIN_REWARD_SERVER_URL`: HTTP scoring services for SWE-bench Verified / SWE-rebench.

The adapter consumes solver records with a `prompt` string and a `task` object. For synthetic tasks, `SYNTHESISED_TASKS_ROOT` contains the matching `train.jsonl` and per-task grading files. The flat release Parquet must be materialized into that form with verified source image digests before use.

## Running a Round

1. Start a Ray cluster spanning your training and rollout nodes (for example, one 8-GPU training node, three rollout nodes with 24 GPUs in total, and a separate evaluation node).
2. Export the service URLs and dataset paths, then launch from the Ray head node:

```bash
export MODEL_PATH="Qwen/Qwen3.5-4B"
export TRAIN_DATASET="/path/to/round0/train.jsonl"
export EVAL_DATASET="/path/to/verified/eval.jsonl"
export FSDP_RESOURCE_NAME="nodes:192.0.2.1"
export VLLM_RESOURCE_NAME="nodes:192.0.2.2,192.0.2.3,192.0.2.4"
export EVAL_RESOURCE_NAME="nodes:192.0.2.5"
export OUT_DIR="./runs/openfrognano-round0"

bash recipes/run_round0.sh
```

Replace the example node addresses with your Ray nodes. The recipes default to the Ray resource labels `frognano_fsdp`, `frognano_rollout` and `frognano_eval` when no selectors are supplied. Reserve a separate eval node with at least `VLLM_TP_SIZE` GPUs. The default worker uses one tensor-parallel engine and the same evaluation settings as the producer. After its engines start, the evaluation worker allows 1,200 seconds for the controller and runners to initialize. Use `--eval.async_startup_timeout` to adjust that wait. Model files, the eval dataset and the run directory must be accessible to both drivers. The Verified Hermes and scorer endpoints must support `GET /v1/molt_eval/capabilities` with `cancel_protocol: 1` for the default cancellation policy. For a custom worker layout or environment, set `ASYNC_EVAL_WORKER_CONFIG` to a worker JSON file with `args` and optional `env`.

All three recipes use Transformer Engine attention by default. Set `FSDP_ATTN_IMPLEMENTATION=sdpa` to use PyTorch SDPA. The global training batch size defaults to 256. Sampling overlaps the previous batch’s update with a one-batch queue. During weight synchronization, vLLM pauses and resumes in-flight generation.

The recipes use `--parallel-startup` and queue the initial checkpoint and every tenth optimizer step under `$OUT_DIR/async-eval`. Evaluation uses temperature 0.6 and training rollouts use 1.0. Use a fresh output directory for each run. Set `EVAL_EXECUTION=sync` for inline evaluation including the final checkpoint, or `EVAL_EXECUTION=off` for training only. Pass `--no-parallel-startup` to initialize the training models serially.

After Round 0 finishes, synthesize Round 1 tasks with **OpenFrogNano-TaskPilot** using the Round 0 checkpoint as the online solver, then launch `run_round1.sh` (and repeat for `run_round2.sh`).
