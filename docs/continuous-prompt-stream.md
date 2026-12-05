# Continuous prompt sampling

The RL CLI accepts `--train.continuous_prompt_stream` (default: off). The
Frognano `run.sh` forwards it to both the ordinary and `--parallel-startup` entry:

```bash
RUN_DIR=/path/to/prepared/run bash examples/scripts/frognano/workspace/runs/frognano-rl/run.sh \
  --train.continuous_prompt_stream --train.max_steps 100
```

The dataset is shuffled with `train.seed + pass_index` and read repeatedly.
`train.num_episodes` is ignored in this mode. With 194 prompts and a rollout
batch of 32, the first six batches consume 192 prompts; the next batch can
consume the remaining two and the next pass's first 30. Filtering can still
reduce the usable training batch. Repeated tasks across passes remain separate
rollout groups. Partial rollout retains its completion-order batching.
Each continuous sampling call has a finite attempt budget, so even a fully
filtered batch returns control to the step-limit check.

`train.max_epochs` still means optimization passes over one rollout batch;
keep it at 1 with `force_on_policy`. In the Frognano recipe, skipped optimizer
updates do not advance `global_step`. A positive `max_steps` is required, and
queued speculative batches cannot update beyond it. If all batches keep being
filtered or skipped, the requested update count cannot be reached automatically.

Use step-based evaluation and checkpoint saving. Episode-end evaluation,
episode-end HF export, dropping the last batch, rollout-file replay, and
`ckpt.warm_resume_rollouts` conflict with this mode and are rejected. Initial
and final evaluation remain available. Turning the flag off preserves the
existing finite-episode behavior.

Checkpoints preserve the current pass, dataloader cursor, and compact
`(pass, position)` records for pending prompts. On resume those prompts are
regenerated under the restored policy; live Ray handles and old trajectories
are not reused. Keep the dataset, its order, and seed unchanged when resuming.
Switching modes requires `--ckpt.reset_dataloader_state`, which deliberately
restarts data consumption. Metrics `rollout/completed_data_passes` and
`rollout/consumed_prompts` describe data dispatched, including async prefetch;
optimizer steps describe training progress.
