Asynchronous weights-only evaluation
===================================

Development status
------------------

This is an opt-in implementation. CPU unit tests cover queue ownership,
publication, cancellation and training integration. GPU startup, a complete
200-question evaluation, remote Docker cleanup and checkpoint reload still
require machine validation. Do not enable it on a running/frozen training run.

The first version evaluates immutable HF exports only. Evaluation results never
save ``best`` weights, rank training checkpoints or restore optimizer state.
Existing DCP saves remain independent. Initial and optimizer-step evaluation are
supported; episode-end and final evaluation are rejected in async mode.

Startup and handoff
-------------------

Add these options to a new training invocation (serial or parallel entrypoint)::

    --eval.execution async
    --eval.async_dir /shared/new-run/async-eval
    --eval.async_worker_config /shared/new-run/eval-worker.json
    --eval.eval_at_start
    --eval.steps 10
    --eval.fast_eval
    --eval.pass_k 0 --eval.avg_k 3 --eval.seeds 42

The worker configuration is JSON containing ``args`` (an array of CLI arguments)
and optional ``env`` (a string-to-string mapping). Supply the normal model,
dataset, data-field, agent and inference arguments for the eval-only CLI. For
example, the resource/cadence portion is::

    {
      "args": [
        "--actor.model_name_or_path", "/shared/initial-hf",
        "--actor.num_nodes", "0",
        "--train.agent_path", "/shared/molt/examples/python/agents/hermes_swe_rebench.py",
        "--data.prompt_dataset", "/shared/eval.jsonl",
        "--eval.dataset", "/shared/eval.jsonl",
        "--data.apply_chat_template",
        "--eval.fast_eval", "--eval.pass_k", "0", "--eval.avg_k", "3",
        "--eval.seeds", "42", "--eval.max_inflight_prompts", "200",
        "--eval.max_len", "131072", "--eval.max_turns", "150",
        "--eval.temperature", "0.6", "--eval.top_p", "1.0",
        "--eval.max_new_tokens", "8192",
        "--vllm.num_engines", "2", "--vllm.tensor_parallel_size", "4",
        "--rollout.num_runners", "32",
        "--ray.vllm_resource_name", "nodes:<eval-node-ip>",
        "--ray.fsdp_resource_name", "nodes:<eval-node-ip>",
        "--ckpt.disable_final_save"
      ],
      "env": {
        "MOLT_GENERATOR_NODE_IP": "<eval-node-ip>",
        "HERMES_EVAL_SERVER_URL": "http://<eval-node-ip>:<hermes-port>",
        "SWE_REWARD_SERVER_URL": "http://<eval-node-ip>:<score-port>",
        "MOLT_TRAJECTORY_DIR": "/shared/new-run/eval-trajectories",
        "SWE_ROLLOUT_ARTIFACT_ROOT": "/shared/new-run/eval-artifacts"
      }
    }

This is a configuration fragment, not a launch script: retain the task-specific
prompt/label options, catalogs, network policy, inference backend and prepared
environment setup used by the existing eval recipe. Producer and consumer
recipes must match. The initial worker model must be a local, vLLM-compatible HF
directory with the same configuration as the exported policies.

The launcher checks that eval nodes are disjoint from training/rollout roles,
then starts the independent worker process before training allocates its models.
Eval engine initialization overlaps training and rollout initialization. Training
does not wait for eval readiness or baseline scores. The baseline is exported
from the actual loaded policy before its first update, including weights-only
loads; full-state resume does not add another baseline.

Both ``eval.execution`` and ``eval.async_worker_config`` are opt-in. Omitting the
worker config permits a separately supervised worker using the same queue::

    python -m molt.cli.train_rl_ray <worker args> \
      --eval.eval_only --eval.async_worker --eval.async_dir /shared/new-run/async-eval

Weights are exported at real optimizer steps 10, 20, etc., independently of
``ckpt.hf_save_steps``. Coincident schedules share one export. HF export still
requires a training safe point; inference, tools and scoring run asynchronously.
Queued/running HF exports are protected from retention and cannot be overwritten.
Temporary retention overage is intentional while these models remain in use.

The default trajectory cap is 600. With one seed and three attempts it derives
200 prompt slots. Explicit prompt capacity cannot exceed the trajectory cap.
The FIFO permits four queued models by default, excluding the running job.
At capacity the next submit applies backpressure; no checkpoint is silently
skipped. A worker failure therefore does not immediately stop training, but
eventually reaches the configured queue capacity. Monitor ``worker-console.log``
and the per-job state; there is no automatic worker restart.

Cutoff and remote cancellation
-----------------------------

The native fast-eval scoring rule is unchanged: for 200 questions, 198 completed
prompt groups trigger cutoff; outstanding attempts retain the native zero/valid
group rules. The worker publishes ``result.json`` once, closes admission to the
old model version, aborts dedicated vLLM requests, cancels remote tasks and waits
only for cancellation/cleanup acknowledgement. It never waits for natural tail
completion. The default cleanup deadline is 120 seconds.

Old sessions, including queued runner RPCs and delayed HTTP callbacks, are fenced
with an attempt-specific version. Reload clears the KV prefix cache. Admission
opens only after all engines and runners have prepared the new version.

The Hermes example adapter supports this through two opt-in service adapters.
Install them in NEW dedicated eval service processes, after preserving the
existing catalog, artifact-validator and network setup::

    from molt.integrations.eval_control import install_hermes_control
    install_hermes_control(trajectory_server)

    from molt.integrations.eval_control import install_scorer_control
    install_scorer_control(swe_reward_server)

Alternatively ``python -m molt.cli.eval_service --kind hermes --module
trajectory_server -- serve ...`` wraps the native entrypoint. The scorer variant
uses ``--kind scorer --file /path/to/swe_reward_server.py -- ...``. An optional
``--setup module:function`` installs the existing service-specific hooks first.
Never restart shared/production services to install these adapters.

The adapters advertise ``/v1/molt_eval/capabilities`` and acknowledge exact
session/task cancellation at ``/v1/molt_eval/cancel``. Hermes fences environment
creation, stops that session's sandbox and awaits episode exit. The scorer stops
only its owned harness process group and awaits native container cleanup. A
cancel arriving before the original request leaves a tombstone that prevents
later execution. Unmarked training requests keep the native path. An optional
``MOLT_EVAL_CONTROL_TOKEN`` protects control requests; propagate the same token
to the worker and the two eval services.

Other agent implementations must implement the runner cancellation contract or
``ChatAgent.cancel(ctx)``. A worker-wide ``eval.async_cleanup_hook=module:function``
can handle another remote backend; it receives the versioned job and must return
``{"clean": true}`` only after scoped cleanup. Client/Ray cancellation alone is
not a cleanup acknowledgement. Unsupported backends fail closed.

Artifacts and lifecycle
-----------------------

Each job writes immutable metrics to ``jobs/<job-id>/result.json`` with the
checkpoint step, snapshot identity, recipe and request version. Attempt
directories retain native scheduling, completed samples and cleanup evidence.
Scores are not backfilled by late completions. Metrics are independent JSON
artifacts; uploading them to the training W&B run is outside this first version.
Snapshot identities hash configuration and safetensors headers and record shard
size/mtime, rather than reading all weight payloads on the training critical path.

Only zero-length U8 ``*_extra_state`` placeholders are removed in a private
vLLM model view. Real weight tensors and original training exports are preserved.
After successful cleanup the view is removed and the source retention pin is
released. No optimizer or DCP conversion is performed.

After training updates finish, the producer closes the queue and the worker
drains submitted jobs and releases its own actors, engines/router and placement
group. An auto-launching driver remains alive until its child exits, so a parent
systemd cgroup cannot prematurely kill pending evaluations. This wait happens
after training, not between optimizer updates. A separately supervised worker
can outlive the producer. Use a unique queue and checkpoint output directory for
each driver invocation, including resume. A lifetime producer lock prevents a
duplicate invocation from taking ownership of an active producer's queue.

Failure during loading/running/cleanup marks a job ``failed_dirty`` and prevents
another model from running. The source remains pinned and any published score
remains immutable. A restarted worker also refuses interrupted jobs. After
independently verifying removal of that job's remote resources, an operator may
record explicit recovery through ``EvalQueue.recover(job_id,
cleanup_receipt=..., retry=False)``. Unpublished jobs alone may be explicitly
retried with ``retry=True``; attempt artifacts are retained and a fresh request
version is used. The receipt is an operator assertion, not automatic proof of
remote cleanup. A timeout never revokes live ownership or silently starts a new
worker.

The queue directory must be on a filesystem supporting POSIX flock and atomic
rename, with permissions shared by the producer and Ray workers. Hardware
acceptance must include cancellation during an active tool and during scoring,
two checkpoint reloads, no cross-version callbacks, initial eval concurrent with
real training updates, source retention, and resource release. Approximately
70-minute cutoff-to-next-eval throughput has not yet been validated.

Correctness experiment scope
----------------------------

The proposed experiment separates real startup acceptance from eval acceptance.
For real startup, 141G-2 initializes eval, 96G-1/2 initialize training, and 96G-3/4
initialize rollout concurrently. This briefly reserves all five machines' GPUs,
without starting optimizer updates. At readiness the experiment releases the
four 96G machines' GPU resources; 141G-2 then continues eval acceptance. A CPU
producer submits existing immutable checkpoints as logical initial/step-10 jobs.
Dedicated Hermes/scorer processes use CPU only. There is no training/eval
workload overlap or throughput measurement.

Supplementary startup dependency checks use controlled CPU stand-ins for the training and
rollout initialization branches. Hold those branches and observe eval
initialization starting independently; separately hold eval initialization and
observe the producer continuing to publish initial/periodic jobs. The trace
must show one worker launch, no wait for initial scores, and an initial snapshot
published before simulated updates. These tests establish orchestration and
waiting relationships, not real FSDP/GPU startup correctness or resource
contention in the final training topology.

The end-to-end checks then cover FIFO execution, checkpoint pinning,
attempt-specific trajectory bindings, native fast-cutoff metrics recomputed from
the identical frozen sample set, active tool/scorer cancellation, and safe model
reload. Explicit ``eval_weight_fingerprint`` diagnostics on idle fenced engines
can check A-to-B-to-A parameter restoration, alongside fixed-input probes. A
failed cleanup must leave the next model unstarted and retain the source pin.
Independent stochastic eval runs are not required to produce identical scores.
No throughput, utilization or real training/eval overlap conclusion is part of
this experiment.
