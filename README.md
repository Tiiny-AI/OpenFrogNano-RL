# OpenFrogNano-RL

[![Model](https://img.shields.io/badge/HuggingFace-Tiiny%2FOpenFrogNano--4B-yellow)](https://huggingface.co/Tiiny/OpenFrogNano-4B)
[![Dataset](https://img.shields.io/badge/Dataset-Tiiny%2FOpenFrogNano--Tasks-blue)](https://huggingface.co/datasets/Tiiny/OpenFrogNano-Tasks)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**OpenFrogNano-RL** is the multi-turn agentic reinforcement learning and SFT training engine used to train **OpenFrogNano-4B**, a 4B-parameter open-source coding agent built on `Qwen/Qwen3.5-4B` via **Loop RL** (*OpenFrogNano: Training 4B Coding Agents via Loop RL*, Tiiny AI).

OpenFrogNano-RL builds on an FSDP2 + Ray + vLLM architecture and adds the core algorithmic and systems features required for long-horizon software-engineering RL:

- **Binary-TV DPPO (Divergence Proximal Policy Optimization)** with GRPO group-relative advantages ($\delta = 0.2$, $C = 3.0$, $\epsilon = 10^{-6}$), zero KL penalty, zero entropy bonus, and zero-variance group filtering.
- **Strict truncation-aware reward shaping** (giving `0.0` reward to budget-truncated rollouts, including passing patches, to eliminate length/truncation collapse).
- **Long-horizon multi-turn coding rollouts** (64K → 96K context, 75 → 150 turns) over containerized SWE repositories via Ray actor pools and `vllm-router` consistent hashing.
- **FSDP2 + Context Parallelism (`cp_size=2/4`) + chunked fused LM-head log-probs** for memory-efficient 64K–128K BF16/FP32 training without materializing full vocabulary logits.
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
│   ├── cli/                 # Entrypoints: train_rl_ray.py, train_rl_ray_parallel.py, train_sft.py
│   ├── models/              # FSDP2 Actor/Reference/Critic wrappers & chunked fused log-prob kernels
│   ├── trainer/
│   │   ├── algorithm/       # Binary-TV DPPO (frognano.py), GRPO, PPO, OPD advantage/loss modules
│   │   ├── rollout/         # Multi-turn Ray runner pool, vLLM router gateway, continuous stream
│   │   ├── vllm/            # Async vLLM engine actors & batched NCCL weight-sync worker extension
│   │   └── workers/         # PolicyModelActor, ReferenceModelActor, CriticModelActor
│   └── utils/               # FSDP2 strategy, DCP checkpointing, eval config, logging
├── examples/
│   ├── openfrognano/        # 3-round OpenFrogNano Loop RL launch recipes (Round 0 / 1 / 2)
│   ├── python/agents/       # Multi-turn coding agents (Hermes SWE-rebench / TaskPilot, OpenCode)
│   └── scripts/             # Quick-start SFT / RL and Slurm reference scripts
└── tests/unit/              # CPU unit test suite covering DPPO, FrogNano config, fused log-probs, vLLM/placement
```

---

## Installation

OpenFrogNano-RL targets Python 3.12 with PyTorch (FSDP2), Ray, vLLM, and NeMo AutoModel:

```bash
pip install -e .
```

For multi-turn SWE task synthesis, containerized grading (`swe_grader`), and sandbox orchestration (`swe_sandbox`), see the companion repository **OpenFrogNano-TaskPilot**.

---

For a dedicated Hermes evaluation host, install the matching OpenFrogNano-Hermes checkout (0.2.0 or later) and the RL package. The optional `hermes` extra declares this dependency. The eval service wraps `trajectory_server.service` and waits for the cancelled episode and its Docker cleanup before acknowledging cancellation.

## Quickstart: Reproducing OpenFrogNano Loop RL

See [examples/openfrognano/README.md](examples/openfrognano/README.md) for full details on launching the 3-round schedule:

```bash
# Round 0: Qwen/Qwen3.5-4B, 64K context, 75 turns, Binary-TV DPPO
MODEL_PATH="Qwen/Qwen3.5-4B" \
TRAIN_DATASET="/path/to/round0.jsonl" \
OUT_DIR="./runs/openfrognano-round0" \
bash examples/openfrognano/run_round0.sh

# Round 1: Round 0 checkpoint on Round 1 TaskPilot tasks (64K context, 75 turns)
MODEL_PATH="./runs/openfrognano-round0/hf" \
TRAIN_DATASET="/path/to/round1.jsonl" \
OUT_DIR="./runs/openfrognano-round1" \
bash examples/openfrognano/run_round1.sh

# Round 2: Round 1 checkpoint on Round 2 TaskPilot tasks (96K context, 150 turns, CP=4)
MODEL_PATH="./runs/openfrognano-round1/hf" \
TRAIN_DATASET="/path/to/round2.jsonl" \
OUT_DIR="./runs/openfrognano-round2" \
bash examples/openfrognano/run_round2.sh
```

---

## Running Unit Tests

```bash
pytest tests/unit/ -q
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
