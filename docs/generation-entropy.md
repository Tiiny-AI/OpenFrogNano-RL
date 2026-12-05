# Generation entropy monitoring

`--actor.log_entropy` records a detached full-vocabulary Shannon entropy without
changing the policy loss. It is independent of `--actor.entropy_coef`, which
continues to control entropy regularization. The monitoring flag defaults to off.

```bash
--actor.log_entropy --actor.entropy_log_steps 1
```

The fused implementation supports the non-packed Qwen3.5 TP1 LM-head path.
Unsupported paths fail explicitly rather than materializing full logits to satisfy
a monitoring request. OPD hidden/support extraction is not supported. If entropy
regularization is already enabled, monitoring can reuse its detached entropy.

The exported scalars are:

| Metric | Meaning |
|---|---|
| `train/generation_entropy` | Token-weighted full-distribution entropy, in nats |
| `train/generation_entropy_tokens` | Number of eligible generated token positions |
| `train/generation_entropy_temperature` | Actor log-prob temperature used for entropy |

The context comes from the batch's rollouts; the distribution comes from the
actor's training forward. With asynchronous generation this is different from
entropy at the time the rollout engine sampled the token. Top-p truncation is not
applied. For FrogNano DPPO the temperature and top-p are both 1.

The mask is the original training `action_mask`, before DPPO's Binary-TV gradient
filter. Prompt, tool observations, padding, and any stale partial-rollout prefix
already removed from `action_mask` are excluded. DPPO-filtered positions and
zero-advantage positions remaining in the batch are included. Entire groups
discarded before training are not measured. This is a statistic of the batch
admitted to training, not all generated trajectories.

Each microbatch accumulates a detached FP64 entropy sum and token count on the
GPU. A single two-element SUM reduction at the end of the fit combines ranks;
model-parallel replicas are removed from the exported count. Empty global masks
and unsampled steps omit the metric. The existing W&B scalar logger already maps
`train/*` to `train/global_step`; no new logger or dashboard service is required.

Cadence uses `(controller_global_step + 1) % entropy_log_steps == 0`, including
after checkpoint restoration. Frozen and skipped optimizer updates do not export
entropy. In DPPO's single accumulation window, the value logged at completed
global step `n+1` describes the training forward of actor version `n`, consistent
with the loss recorded for that update. Other optimizers with multiple windows
per fit average the forwards performed during that fit.

The fused head maintains the existing log-prob normalizer and backward. For each
vocabulary tile, monitoring reuses its logits and exponentials, and adds a
shifted first-moment accumulator. If `m` is the running maximum, `S` is
`sum(exp(z-m))` and `Q` is `sum(exp(z-m)*(z-m))`, then entropy is `log(S)-Q/S`.
When the maximum changes, both accumulators are rescaled to the new origin.
The entropy output is marked non-differentiable and is not saved for backward.
A compiled elementwise reduction avoids another tile-sized temporary.

Initial H20-3e experiments with synthetic BF16 tensors at actual Qwen3.5-4B
dimensions (hidden 2560, vocabulary 248320, 2048-by-4096 tiles) measured 64K
LM-head forward/backward time of 8.417 seconds without monitoring and 8.486 seconds
with monitoring, with a 0.50 MiB increase in peak allocated memory. These figures
exclude the Transformer backbone, optimizer, and distributed communication and
are not an end-to-end RL performance guarantee. Full-vocabulary reference checks
had maximum entropy error below 2e-6 nats and identical selected log-probs and
gradients. Real RL validation artifacts are under
`runs/frognano-rl/diagnostics/entropy-monitoring-20261109/rl` in the workspace.

The subsequent real 2-GPU FSDP + TP4 rollout experiment initialized from round0
HF step120 with a fresh Adam optimizer. Two updates exported entropies 0.533063
and 0.495392 nats; counts matched the independent DPPO counters. FP64 checks on
actual actor logits had maximum absolute error 7.79e-7 nats. Exact rollout replay
with monitoring off measured a single warm update at 85.819 seconds versus
85.999 seconds on (+0.21%); the existing last-rank allocated-peak field differed
by 1.69 MiB. The cold first update was 41.52 seconds longer with monitoring and
includes compilation/oracle/cache effects. These short-run observations are not
an end-to-end performance guarantee.

Full-model training is not bitwise reproducible in this stack. A fixed-weight,
fixed-input 2-rank off/off/on/off backward probe preserved scores, loss, and
LM-head hidden gradients bitwise, but repeated OFF runs already differed in
backbone parameter gradients. Monitoring does not establish deterministic full
training or optimizer-state equivalence; the detailed research report records
both the original strict comparison failure and its controls.
