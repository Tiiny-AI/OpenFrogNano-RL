# OpenFrogNano 3-Round Loop RL Recipes

This directory provides launch recipes for **OpenFrogNano-4B** (from `Qwen/Qwen3.5-4B`) across three Loop RL rounds.

## Schedule Overview

| Round | Starting Checkpoint | Training Tasks | Context (`max_len`) | Max Turns | Optimizer Steps | FSDP CP | Loss & Hyperparameters |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Round 0** | `Qwen/Qwen3.5-4B` | 194 TaskPilot tasks (`round0`) | 65,536 (64K) | 75 | 100 | 2 | Binary-TV DPPO ($\delta=0.2, C=3.0$), GRPO, $B=32 \times 8$, `lr=1e-6`, `presence_penalty=0.0`, strict `0.0` truncation reward |
| **Round 1** | `Tiiny/OpenFrogNano-4B-Round0` | 300 Round 1 TaskPilot tasks (calibrated on Round 0 policy) | 65,536 (64K) | 75 | 200 | 2 | Same |
| **Round 2** | `Tiiny/OpenFrogNano-4B-Round1` | 300 Round 2 TaskPilot tasks (calibrated on Round 1 policy) | 98,304 (96K) | 150 | 70 | 4 | Same |

## Required External Services

Multi-turn coding rollouts (`examples/python/agents/hermes_swe_rebench.py`) interact with containerized repository sandboxes and scoring endpoints over HTTP:

- `HERMES_TRAIN_SERVER_URL`: Hermes trajectory execution server for training tasks.
- `HERMES_EVAL_SERVER_URL`: Hermes trajectory execution server for SWE-bench Verified evaluation.
- `SYNTHESISED_TASKS_ROOT`: Local/shared directory containing TaskPilot-synthesized task packages.
- `SYNTHESISED_GRADER_URL`: HTTP grading service for TaskPilot tasks (bundled in `OpenFrogNano-TaskPilot`).
- `SWE_REWARD_SERVER_URL` / `SWE_TRAIN_REWARD_SERVER_URL`: HTTP scoring services for SWE-bench Verified / SWE-rebench.

The adapter consumes solver records with a `prompt` string and a `task` object. For synthetic tasks, `SYNTHESISED_TASKS_ROOT` contains the matching `train.jsonl` and per-task grading files. The flat release Parquet must be materialized into that form with verified source image digests before use.

## Running a Round

1. Start a Ray cluster spanning your training and rollout nodes (for example, 1 training node with 8 GPUs and 3 rollout nodes with 24 GPUs).
2. Export the service URLs and dataset paths, then launch from the Ray head node:

```bash
export MODEL_PATH="Qwen/Qwen3.5-4B"
export TRAIN_DATASET="/path/to/round0/train.jsonl"
export EVAL_DATASET="/path/to/verified/eval.jsonl"   # optional
export OUT_DIR="./runs/openfrognano-round0"

bash examples/openfrognano/run_round0.sh
```

After Round 0 finishes, synthesize Round 1 tasks with **OpenFrogNano-TaskPilot** using the Round 0 checkpoint as the online solver, then launch `run_round1.sh` (and repeat for `run_round2.sh`).
