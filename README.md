# OpenFrogNano-RL

[![Model](https://img.shields.io/badge/HuggingFace-Tiiny%2FOpenFrogNano--4B-yellow)](https://huggingface.co/Tiiny/OpenFrogNano-4B)
[![Dataset](https://img.shields.io/badge/Dataset-Tiiny%2FOpenFrogNano--Tasks-blue)](https://huggingface.co/datasets/Tiiny/OpenFrogNano-Tasks)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**OpenFrogNano-RL** trains **OpenFrogNano-4B**, a dense coding agent based on `Qwen/Qwen3.5-4B`, through three rounds of multi-turn reinforcement learning (*OpenFrogNano: Training 4B Coding Agents via Loop RL*, Tiiny AI).

The official recipes use FSDP2 for training, Ray for distributed execution and vLLM for rollout inference.

- **Binary-TV DPPO (Divergence Proximal Policy Optimization)** with GRPO group-relative advantages ($\delta = 0.2$, $C = 3.0$, $\epsilon = 10^{-6}$), zero KL penalty, zero entropy bonus, and zero-variance group filtering.
- **Strict truncation-aware reward shaping** (giving `0.0` reward to budget-truncated rollouts, including passing patches, to eliminate length/truncation collapse).
- **Long-horizon multi-turn coding rollouts** (64K → 96K context, 75 → 150 turns) over containerized SWE repositories via Ray actor pools and `vllm-router` consistent hashing.
- **FSDP2 across all training GPUs (CP=1), activation offload in Round 2 and chunked fused LM-head log-probs** for memory-efficient 64K–128K BF16/FP32 training without materializing full vocabulary logits.
- **Continuous prompt streaming & async evaluation** with decoupled HF checkpoint export cadence and full DCP resume support.

---

## Results Summary (OpenFrogNano-4B)

Trained purely from `Qwen/Qwen3.5-4B` across 3 Loop RL rounds on 794 TaskPilot-synthesized Python tasks (zero SFT distillation, 370 optimizer steps, ~5,330 H20 GPU-hours end-to-end):

| Model | Params | SWE-bench Verified (`avg@3` / `pass@3`) | SWE-bench Pro V2 (`avg@3` / `pass@3`) |
| :--- | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` (Base) | 4B | 40.73% / 56.6% | 31.93% / 46.9% |
| `Tiiny/OpenFrogNano-4B-Round0` (`step100`) | 4B | 51.41% / — | — |
| `Tiiny/OpenFrogNano-4B-Round1` (`step200`) | 4B | 57.61% / — | — |
| **`Tiiny/OpenFrogNano-4B`** (`Round 2 step70`) | **4B** | **61.33% / 71.80%** | **51.61% / 66.82%** |

*(All evaluations run under the same Hermes-based harness with Qwen3.5's native tool-calling format, 128K context, 150 turns, 3 seeds; 500 tasks on SWE-bench Verified and 642 tasks on SWE-bench Pro V2.)*

---

## Repository Layout

```text
OpenFrogNano-RL/
├── molt/
│   ├── agents/              # Agent interfaces and the Hermes SWE training adapter
│   ├── cli/                 # RL and SFT launchers and the evaluation service
│   ├── models/              # FSDP2 Actor/Reference/Critic wrappers & chunked fused log-prob kernels
│   ├── trainer/
│   │   ├── algorithm/       # Advantage estimators and FrogNano reward shaping
│   │   ├── fsdp/            # FSDP2 strategy, checkpointing and weight synchronization
│   │   ├── rollout/         # Multi-turn Ray runner pool, vLLM router gateway, continuous stream
│   │   ├── vllm/            # Async vLLM engine actors & batched NCCL weight-sync worker extension
│   │   └── workers/         # PolicyModelActor, ReferenceModelActor, CriticModelActor
│   └── utils/               # Configuration, evaluation helpers and logging
├── recipes/                 # Training recipes for OpenFrogNano rounds 0, 1 and 2
├── dockerfile/              # GPU training image and entrypoint
└── tests/                   # Unit tests and distributed training checks
```

---

## Installation

Install from the repository root with Python 3.12 in your training environment.

```bash
python -m pip install -e .
```

OpenFrogNano-TaskPilot generates the training tasks. The SDK provides the shared SWE grader and sandbox packages. Hosts using prepared images need the SDK sandbox package. The RL package declares it through the `swe` extra.

On a dedicated evaluation host, install RL and OpenFrogNano-Hermes 0.2.0 or later. The `hermes` extra declares this dependency. The RL evaluation service wraps `trajectory_server.service` to coordinate rollout cancellation and Docker cleanup.

---

## Quickstart

The three recipes use the same training entry point, `python -m molt.cli.train_rl_ray --parallel-startup`. It starts vLLM and FSDP concurrently. By default, a separate Ray worker evaluates checkpoints asynchronously. Configure the Hermes and scoring endpoints, shared paths and Ray resources before launching. [Recipe setup](recipes/README.md#running-a-round)

```bash
export EVAL_DATASET="/path/to/verified/eval.jsonl"

# Round 0: Qwen/Qwen3.5-4B, 64K context, 75 turns, Binary-TV DPPO
MODEL_PATH="Qwen/Qwen3.5-4B" \
TRAIN_DATASET="/path/to/round0.jsonl" \
OUT_DIR="./runs/openfrognano-round0" \
bash recipes/run_round0.sh

# Round 1: Round 0 checkpoint on Round 1 TaskPilot tasks (64K context, 75 turns)
MODEL_PATH="./runs/openfrognano-round0/hf" \
TRAIN_DATASET="/path/to/round1.jsonl" \
OUT_DIR="./runs/openfrognano-round1" \
bash recipes/run_round1.sh

# Round 2: Round 1 checkpoint on Round 2 TaskPilot tasks (96K context, 150 turns, CP=1 with activation offload)
MODEL_PATH="./runs/openfrognano-round1/hf" \
TRAIN_DATASET="/path/to/round2.jsonl" \
OUT_DIR="./runs/openfrognano-round2" \
bash recipes/run_round2.sh
```

For inline evaluation, set `EVAL_EXECUTION=sync`. For a training-only run, set `EVAL_EXECUTION=off` and omit `EVAL_DATASET`.

---

## Running Unit Tests

GitHub Actions builds the wheel and runs the CPU checks for round recipes, Ray environment forwarding and asynchronous evaluation. To run the full unit suite in a configured training environment:

```bash
python -m pytest tests/unit/ -q
```

---

## Citation

```bibtex
@article{zhang2026openfrognano,
  title   = {OpenFrogNano: Training 4B Coding Agents via Loop RL},
  author  = {Zhang, Shuhuai and Song, Yixin and Mi, Zeyu},
  year    = {2026},
  note    = {Tiiny AI Technical Report}
}
```

## License & Notices

Licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions.
