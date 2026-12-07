# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import molt.trainer.rl_trainer as rl_trainer
from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import BaseRLTrainer, RLTrainer


class _RemoteMethod:
    def __init__(self, calls, name, result=None):
        self.calls = calls
        self.name = name
        self.result = result

    def remote(self, *args, **kwargs):
        self.calls.append((self.name, args, kwargs))
        return self.result


class _FitActor:
    def __init__(self, checkpoint_states=None):
        self.calls = []
        self.load_checkpoint_states_or_default = _RemoteMethod(
            self.calls,
            "load_checkpoint_states",
            checkpoint_states or {},
        )
        self.restore_best_metric_tracker = _RemoteMethod(self.calls, "restore_best_metric")
        self.broadcast_to_vllm = _RemoteMethod(self.calls, "broadcast_to_vllm")
        self.load_dataloader_state_dict = _RemoteMethod(self.calls, "load_dataloader_state")
        self.fit = _RemoteMethod(self.calls, "fit")


class _Group:
    def __init__(self, effective_num_actors=4):
        self.calls = []
        self.effective_num_actors = effective_num_actors

    def async_run_method_batch(self, **kwargs):
        self.calls.append(kwargs["method_name"])
        return [None]


@pytest.mark.parametrize('dcp_steps,hf_steps', [(30, 20), (30, -1), (float('inf'), 20)])
def test_independent_dcp_and_hf_schedules(monkeypatch, dcp_steps, hf_steps):
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = SimpleNamespace(logger=SimpleNamespace(logging_steps=1),
        ckpt=SimpleNamespace(save_steps=dcp_steps, hf_save_steps=hf_steps))
    trainer.wandb_logger = trainer.tensorboard_logger = None
    trainer.best_eval_metric_key = trainer.best_eval_metric_value = trainer._latest_eval_metric_value = None
    trainer.critic_model_group = None
    calls = []
    trainer.actor_model_group = SimpleNamespace(async_run_method=lambda **kw: calls.append(kw) or [])
    monkeypatch.setattr(rl_trainer.ray, 'get', lambda refs: refs)
    for step in range(1, 121):
        trainer.save_logs_and_checkpoints(step, client_states={'global_step': step, 'cursor': step * 32})
    dcp = [call for call in calls if call['method_name'] == 'save_checkpoint']
    hf = [call for call in calls if call['method_name'] == 'export_hf_model']
    assert [call['tag'] for call in dcp] == (
        [f'global_step{s}' for s in (30, 60, 90, 120)] if dcp_steps == 30 else [])
    assert [call['checkpoint_tag'] for call in hf] == (
        [f'global_step{s}' for s in (20, 40, 60, 80, 100, 120)] if hf_steps == 20 else [])
    assert all(call['client_states']['cursor'] == call['client_states']['global_step'] * 32 for call in dcp)


def _experience(advantages=(0.0, 0.0), mask=(True, True), reward=0.0):
    return Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        action_mask=torch.tensor([mask], dtype=torch.bool),
        advantages=torch.tensor([advantages]),
        info={
            "reward": torch.tensor([reward]),
            "score": torch.tensor([reward]),
            "official_resolved_score": torch.tensor([reward]),
            "opencode_action_tokens": torch.tensor([3.0]),
            "response_clip_ratio": torch.tensor([0.25]),
        },
        response_length=torch.tensor([sum(mask)]),
        total_length=torch.tensor([3]),
        truncated=torch.tensor([False]),
    )


def _trainer(experiences):
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(
            force_on_policy=True,
            force_sync_mode=True,
            async_queue_size=1,
            partial_rollout_enable=False,
        ),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(estimator="grpo"),
            kl=SimpleNamespace(init_coef=0.0, use_loss=False, target=None),
        ),
        actor=SimpleNamespace(entropy_coef=None, aux_loss_coef=0.0),
        rollout=SimpleNamespace(batch_size=1, n_samples_per_prompt=2),
    )
    trainer.experience_maker = SimpleNamespace(build_experiences=lambda _: experiences)
    trainer.tokenizer = SimpleNamespace(decode=lambda *_args, **_kwargs: "sample")
    trainer.actor_model_group = _Group()
    trainer.reference_model_group = None
    trainer.critic_model_group = None
    trainer.freezing_actor_steps = 0
    trainer.vllm_engines = object()
    trainer.kl_ctl = SimpleNamespace(value=0.0, update=lambda *_args: None)
    trainer.train_calls = []
    trainer.broadcast_calls = 0

    def policy_train(train_actor=True):
        trainer.train_calls.append(train_actor)
        return {"policy_loss": 1.0}

    def broadcast_to_vllm():
        trainer.broadcast_calls += 1

    trainer.policy_train = policy_train
    trainer.broadcast_to_vllm = broadcast_to_vllm
    return trainer


@pytest.fixture(autouse=True)
def _local_controller(monkeypatch):
    monkeypatch.setattr(rl_trainer, "balance_experiences", lambda samples, _args, effective_num=None: samples)
    monkeypatch.setattr(rl_trainer.ray, "get", lambda refs: refs)


def _fit_trainer(checkpoint_states=None):
    trainer_cls = RLTrainer.__ray_metadata__.modified_class
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.args = SimpleNamespace(
        ckpt=SimpleNamespace(reset_dataloader_state=False),
    )
    trainer.trainer_actor = _FitActor(checkpoint_states)
    trainer.generator_actor = _FitActor()
    return trainer


@pytest.mark.parametrize(
    ("opd_mode", "opd_top_k", "min_tokens", "enable_loss_mask"),
    [
        ("topk", 1024, 0, True),
        ("full_vocab_reverse_kl", 0, 128, True),
        ("sampled", 0, 128, False),
    ],
)
def test_opd_enables_repetition_detection(monkeypatch, opd_mode, opd_top_k, min_tokens, enable_loss_mask):
    from molt.trainer.rollout import router

    monkeypatch.delenv("MOLT_RUNNER_NODE_IP", raising=False)
    runner_calls = []

    class FakeRunnerActor:
        @classmethod
        def options(cls):
            return cls

        @staticmethod
        def remote(*args, **kwargs):
            runner_calls.append((args, kwargs))
            return SimpleNamespace(ready=_RemoteMethod([], "ready"))

    tokenizer_calls = []

    def get_tokenizer(path, *_args, **_kwargs):
        tokenizer_calls.append(path)
        return object()

    monkeypatch.setattr(rl_trainer, "get_tokenizer", get_tokenizer)
    monkeypatch.setattr(rl_trainer, "prepare_datasets", lambda *_args: (object(), object(), 1))
    monkeypatch.setattr(rl_trainer, "SamplesGenerator", lambda **_kwargs: object())
    monkeypatch.setattr(router, "AgentRunnerActor", FakeRunnerActor)
    strategy = SimpleNamespace(
        args=SimpleNamespace(
            data=SimpleNamespace(
                disable_fast_tokenizer=False,
                tokenizer_name_or_path="teacher-tokenizer",
            ),
            rollout=SimpleNamespace(num_runners=1),
            train=SimpleNamespace(partial_rollout_enable=False, agent_path="agent.py"),
            eval=SimpleNamespace(steps=-1, eval_at_start=False),
            ckpt=SimpleNamespace(save_hf_at_episode_end=False),
            algo=SimpleNamespace(
                advantage=SimpleNamespace(
                    opd_mode=opd_mode,
                    opd_top_k=opd_top_k,
                    opd_repetition_ngram_size=8,
                    opd_repetition_coef=0.0,
                    opd_topk_repetition_min_tokens=min_tokens,
                )
            ),
        )
    )
    actor_cls = rl_trainer.GenerateSamplesActor.__ray_metadata__.modified_class

    actor_cls(
        "model",
        strategy,
        vllm_lock=object(),
        rollout_queue=object(),
        rollout_slots=object(),
    )

    assert tokenizer_calls == ["teacher-tokenizer"]
    assert len(runner_calls) == 1
    _, kwargs = runner_calls[0]
    assert kwargs["model_path"] == "teacher-tokenizer"
    assert kwargs["opd_repetition_ngram_size"] == 8
    assert kwargs["opd_topk_repetition_min_tokens"] == min_tokens
    assert kwargs["enable_repetition_loss_mask"] is enable_loss_mask


def test_fresh_baseline_does_not_perform_initial_refit():
    trainer = _fit_trainer()

    trainer.fit()

    calls = [name for name, _, _ in trainer.trainer_actor.calls]
    assert "broadcast_to_vllm" not in calls


def test_resume_can_reset_prompt_stream_without_resetting_global_step():
    checkpoint = {
        "episode": 0,
        "global_step": 45,
        "total_consumed_prompts": 457,
        "data_loader_state_dict": {"offset": 457},
        "rollout_generator_state_dict": {"next_id": 458},
    }
    trainer = _fit_trainer(checkpoint_states=checkpoint)
    trainer.args.ckpt.reset_dataloader_state = True

    trainer.fit()

    generator_calls = trainer.generator_actor.calls
    assert [name for name, _, _ in generator_calls] == ["fit"]
    assert generator_calls[0][2] == {"episode": 0, "total_consumed_prompts": 0}
    trainer_fit = [call for call in trainer.trainer_actor.calls if call[0] == "fit"]
    assert trainer_fit[0][2] == {"global_step": 45}


def test_generator_stops_at_explicit_max_steps():
    class _Dataloader:
        sampler = None

        def __len__(self):
            return 6000

    calls = []
    actor_cls = rl_trainer.GenerateSamplesActor.__ray_metadata__.modified_class
    actor = actor_cls.__new__(actor_cls)
    actor.args = SimpleNamespace(
        eval=SimpleNamespace(steps=-1),
        train=SimpleNamespace(max_steps=500, num_episodes=1),
        ckpt=SimpleNamespace(save_hf_at_episode_end=False),
    )
    actor.prompts_dataloader = _Dataloader()
    actor.eval_dataloader = None
    actor.samples_generator = SimpleNamespace()
    actor.rollout_slots = SimpleNamespace(get=lambda **_kwargs: 500)
    actor.rollout_queue = SimpleNamespace(put=lambda item, **_kwargs: calls.append(item))
    actor._last_eval_step = -1
    actor._next_eval_step = -1
    actor._eval_at_start = False

    actor.fit(episode=0, total_consumed_prompts=0)

    assert calls == ["done"]


def test_generator_evaluates_before_stopping_at_max_steps():
    class _Dataloader:
        sampler = None

        def __len__(self):
            return 8

    slots = iter((10, 10))
    calls = []
    actor_cls = rl_trainer.GenerateSamplesActor.__ray_metadata__.modified_class
    actor = actor_cls.__new__(actor_cls)
    actor.args = SimpleNamespace(
        eval=SimpleNamespace(steps=1),
        train=SimpleNamespace(max_steps=10, num_episodes=1),
        ckpt=SimpleNamespace(save_hf_at_episode_end=False),
    )
    actor.prompts_dataloader = _Dataloader()
    actor.eval_dataloader = object()
    actor.samples_generator = SimpleNamespace(_dataloader_exhausted=False)
    actor.rollout_slots = SimpleNamespace(get=lambda **_kwargs: next(slots))
    actor.rollout_queue = SimpleNamespace(put=lambda item, **_kwargs: calls.append(item))
    actor._partial_rollout = True
    actor._last_eval_step = 9
    actor._next_eval_step = 10
    actor._eval_at_start = False
    actor._run_eval = lambda: {"eval_num_samples": 1.0}

    actor.fit(episode=0, total_consumed_prompts=0)

    assert calls == [("eval", 10, {"eval_num_samples": 1.0}), "done"]


def test_sample_log_precedes_topk_heavy_object_replacement(monkeypatch):
    experience = _experience(advantages=(1.0, 1.0))
    original = {"sequences": experience.sequences}
    staged = {"sequences": experience.sequences, "opd_topk_ids": object()}
    experience.sequences = None
    experience.heavy_ref = original
    trainer = _trainer([experience])

    def build_experiences(experiences):
        experiences[0].heavy_ref = staged
        return experiences

    fetched = []
    monkeypatch.setattr(rl_trainer.ray, "get", lambda ref: fetched.append(ref) or ref)
    trainer.experience_maker = SimpleNamespace(build_experiences=build_experiences)

    trainer.train_step([experience], global_step=0)

    assert fetched[0] is original
    assert all(item is not staged for item in fetched)


def test_train_step_balances_for_actor_and_reference_worker_counts(monkeypatch):
    trainer = _trainer([_experience()])
    trainer.reference_model_group = _Group(effective_num_actors=16)
    requested = []
    monkeypatch.setattr(
        rl_trainer,
        "balance_experiences",
        lambda samples, _args, effective_num=None: requested.append(effective_num) or samples,
    )

    trainer.train_step([_experience()], global_step=0)

    assert requested == [16]


def test_zero_masked_advantages_skip_actor_update():
    experiences = [_experience(mask=(True, False)), _experience(mask=(True, True))]
    trainer = _trainer(experiences)

    status, step = trainer.train_step(experiences, global_step=7)

    assert step == 8
    assert trainer.actor_model_group.calls == []
    assert trainer.train_calls == []
    assert trainer.broadcast_calls == 0
    assert status["actor_update_skipped_zero_advantages"] == 1.0
    assert status["actor_frozen"] == 0.0
    assert status["timing/policy_train"] == 0.0
    assert status["timing/broadcast"] == 0.0
    assert status["rollout/reward_mean"] == 0.0
    assert status["rollout/num_samples"] == 2.0
    assert status["reward"] == 0.0
    assert status["score"] == 0.0
    assert status["official_resolved_score"] == 0.0
    assert status["opencode_action_tokens"] == 3.0
    assert status["response_clip_ratio"] == 0.25
    assert status["response_length"] == 1.5
    assert status["total_length"] == 3.0
    assert status["truncated"] == 0.0
    assert "policy_loss" not in status
    assert "actor_grad_norm" not in status
    assert "policy_kl" not in status
    assert "policy_clip_ratio" not in status
    assert "is_filter_ratio" not in status
    assert "kl" not in status


def test_fully_is_filtered_actor_fit_skips_vllm_refit():
    experiences = [_experience(advantages=(1.0, 0.0), mask=(True, False))]
    trainer = _trainer(experiences)

    def policy_train(train_actor=True):
        trainer.train_calls.append(train_actor)
        return {
            "policy_loss": 0.0,
            "is_filter_ratio": 1.0,
            "actor_update_skipped_is_filter": 1.0,
        }

    trainer.policy_train = policy_train
    status, _ = trainer.train_step(experiences, global_step=0)

    assert trainer.actor_model_group.calls == ["append"]
    assert trainer.train_calls == [True]
    assert trainer.broadcast_calls == 0
    assert status["actor_update_skipped_is_filter"] == 1.0
    assert status["timing/broadcast"] == 0.0


def test_train_step_reports_padding_without_changing_rollout_stats(monkeypatch):
    real = [_experience() for _ in range(3)]
    padding = _experience(mask=(False, False))
    padding.dp_padding = torch.tensor([True])
    padding.info = {}
    trainer = _trainer([*real, padding])
    monkeypatch.setattr(
        rl_trainer,
        "balance_experiences",
        lambda samples, _args, effective_num=None: [*samples, padding],
    )

    status, _ = trainer.train_step(real, global_step=0)

    assert status["rollout/num_samples"] == 3.0
    assert status["train/dp_padding_samples"] == 1.0
    assert status["response_length"] == 2.0


def test_nonzero_advantage_outside_action_mask_still_skips():
    experiences = [_experience(advantages=(0.0, 4.0), mask=(True, False))]
    trainer = _trainer(experiences)

    status, _ = trainer.train_step(experiences, global_step=0)

    assert status["actor_update_skipped_zero_advantages"] == 1.0
    assert trainer.train_calls == []


@pytest.mark.parametrize("value", [1.0, float("nan")])
def test_nonzero_or_nan_masked_advantage_runs_normal_update(value):
    experiences = [_experience(advantages=(value, 0.0), mask=(True, False))]
    trainer = _trainer(experiences)

    status, _ = trainer.train_step(experiences, global_step=0)

    assert status["actor_update_skipped_zero_advantages"] == 0.0
    assert trainer.actor_model_group.calls == ["append"]
    assert trainer.train_calls == [True]
    assert trainer.broadcast_calls == 1
    assert status["policy_loss"] == 1.0


def test_empty_action_mask_runs_normal_update():
    experiences = [_experience(mask=(False, False))]
    trainer = _trainer(experiences)

    status, _ = trainer.train_step(experiences, global_step=0)

    assert status["actor_update_skipped_zero_advantages"] == 0.0
    assert trainer.train_calls == [True]


@pytest.mark.parametrize(
    "case",
    [
        "force_on_policy",
        "force_sync_mode",
        "async_queue_size",
        "partial_rollout_enable",
        "estimator",
        "critic",
        "reference",
        "kl_coef",
        "kl_loss",
        "kl_target",
        "entropy",
        "aux_loss",
    ],
)
def test_zero_advantages_require_strict_grpo_policy_only_configuration(case):
    experiences = [_experience()]
    trainer = _trainer(experiences)
    if case == "force_on_policy":
        trainer.args.train.force_on_policy = False
    elif case == "force_sync_mode":
        trainer.args.train.force_sync_mode = False
    elif case == "async_queue_size":
        trainer.args.train.async_queue_size = 2
    elif case == "partial_rollout_enable":
        trainer.args.train.partial_rollout_enable = True
    elif case == "estimator":
        trainer.args.algo.advantage.estimator = "reinforce"
    elif case == "critic":
        trainer.critic_model_group = _Group()
    elif case == "reference":
        trainer.reference_model_group = object()
    elif case == "kl_coef":
        trainer.args.algo.kl.init_coef = 0.1
    elif case == "kl_loss":
        trainer.args.algo.kl.use_loss = True
    elif case == "kl_target":
        trainer.args.algo.kl.target = 0.1
    elif case == "entropy":
        trainer.args.actor.entropy_coef = 0.01
    else:
        trainer.args.actor.aux_loss_coef = 0.01

    status, _ = trainer.train_step(experiences, global_step=0)

    assert status["actor_update_skipped_zero_advantages"] == 0.0
    assert trainer.actor_model_group.calls == ["append"]
    assert trainer.train_calls == [True]
    assert trainer.broadcast_calls == 1


@pytest.mark.parametrize('max_steps', [None, 3])
@pytest.mark.parametrize('episodes,eval_steps,empty_final', [(1, 5, False), (2, 5, False), (1, 10, False), (1, 5, True)])
@pytest.mark.parametrize("empty_first", [False, True])
def test_sync_generator_evaluates_final_updated_weights(episodes, eval_steps, empty_final, max_steps, empty_first):
    from collections import deque

    class Dataloader:
        sampler = None

        def __len__(self):
            return 160

        def state_dict(self):
            return {}

    actor_cls = rl_trainer.GenerateSamplesActor.__ray_metadata__.modified_class
    actor = actor_cls.__new__(actor_cls)
    actor.args = SimpleNamespace(
        eval=SimpleNamespace(steps=eval_steps),
        ckpt=SimpleNamespace(save_hf_at_episode_end=False),
        train=SimpleNamespace(
            max_steps=max_steps, num_episodes=episodes, force_sync_mode=True,
            rollout_replay_dir=None, rollout_dump_dir=None,
        ),
    )
    actor.prompts_dataloader = Dataloader()
    actor.eval_dataloader = object()
    actor.generate_kwargs = {}
    actor._partial_rollout = False
    actor._last_eval_step = -1
    actor._next_eval_step = eval_steps
    actor._eval_at_start = True
    actor.vllm_lock = SimpleNamespace(acquire=_RemoteMethod([], 'acquire'), release=_RemoteMethod([], 'release'))
    slots = deque([0])
    actor.rollout_slots = SimpleNamespace(get=lambda **_: slots.popleft(), put=lambda step, **_: slots.append(step))
    state = {'generated': 0, 'trained': 0, 'weights': 0, 'done': 0}
    evaluations = []

    def generate(**_):
        state['generated'] += 1
        if empty_first and state['generated'] == 1:
            return [], {'rollout/dropped/frognano_invalid_group': 32.0}, 32, False
        batch = (state['generated'] - 1 - int(empty_first)) % (6 if empty_final else 5) + 1
        if empty_final and batch == 6:
            return [], {}, 0, True
        return [object()], {}, 32, batch == 5 and not empty_final

    actor.samples_generator = SimpleNamespace(generate_samples=generate, state_dict=lambda: {})

    def consume(payload, **_):
        if payload == 'done':
            state['done'] += 1
        elif payload[0] == 'eval':
            evaluations.append((payload[1], payload[2]['weights']))
            slots.append(state['trained'])
        else:
            state['trained'] += 1
            # The sync trainer releases its slot only after refitting vLLM.
            state['weights'] = state['trained']
            slots.append(state['trained'])

    actor.rollout_queue = SimpleNamespace(put=consume)
    actor._run_eval = lambda: {'weights': state['weights']}
    actor.fit(episode=0, total_consumed_prompts=0)

    updates = min(episodes * 5, max_steps) if max_steps is not None else episodes * 5
    assert evaluations == [(step, step) for step in range(0, updates + 1, eval_steps)]
    assert state['trained'] == updates
    assert state['generated'] == int(empty_first) + (updates if max_steps else episodes * (6 if empty_final else 5))
    assert state['done'] == 1
    assert list(slots) == ([] if max_steps else [updates])


@pytest.mark.parametrize("score,expected", [(1.0, 1.0), (None, 0.5)])
def test_eval_pass_metrics_use_raw_score_with_reward_fallback(score, expected):
    sample = SimpleNamespace(prompts=["P"], group_ids=["g"], rewards=torch.tensor([0.5]),
                             scores=None if score is None else torch.tensor([score]),
                             response_length=torch.tensor([10]), truncated=torch.tensor([True]), info={})
    loader = [(["swe"], ["P"], [None], [None], [None])]
    logs = rl_trainer.compute_eval_metrics(loader, [sample], 1)
    assert logs["eval_swe_pass1"] == expected


def test_frognano_empty_batch_preserves_update_count_and_model_state(monkeypatch):
    trainer = _trainer([])
    trainer.args.algo.frognano = SimpleNamespace(
        enable=True, length_penalty_enable=False, length_alpha=None, length_free_tokens=None
    )
    trainer.batches_consumed = 10
    monkeypatch.setattr(
        rl_trainer, "prepare_frognano_batch", lambda *_a, **_k: ([], {"frognano/zero_variance_groups": 1})
    )
    status, step = trainer.train_step([], 7)
    assert step == 7
    assert trainer.batches_consumed == 11
    assert trainer.train_calls == [] and trainer.broadcast_calls == 0
    assert status["frognano/empty_batch"] == 1


@pytest.mark.parametrize('strict_format', [False, True])
def test_frognano_controller_passes_reward_policy(monkeypatch, strict_format):
    trainer = _trainer([])
    trainer.args.algo.frognano = SimpleNamespace(enable=True, length_penalty_enable=False,
        length_alpha=None, length_free_tokens=None, zero_reward_on_truncation=not strict_format,
        repeated_think_close_penalty=strict_format)
    trainer.batches_consumed = 0
    seen = []
    def prepare(samples, *, group_size, length_penalty, repeated_think_close_penalty):
        seen.append((length_penalty.zero_reward_on_truncation, repeated_think_close_penalty))
        return [], {}
    monkeypatch.setattr(rl_trainer, 'prepare_frognano_batch', prepare)
    trainer.train_step([], 0)
    assert seen == [(not strict_format, strict_format)]


def test_frognano_masked_update_does_not_refit(monkeypatch):
    experiences = [_experience(advantages=(1.0, -1.0))]
    trainer = _trainer(experiences)
    trainer.args.algo.frognano = SimpleNamespace(
        enable=True, length_penalty_enable=False, length_alpha=None, length_free_tokens=None
    )
    trainer.batches_consumed = 4
    trainer.policy_train = lambda **_: {"actor_update_skipped_is_filter": 1.0}
    monkeypatch.setattr(rl_trainer, "prepare_frognano_batch", lambda samples, **_: (samples, {}))
    status, step = trainer.train_step(experiences, 3)
    assert step == 3
    assert trainer.broadcast_calls == 0
    assert status["frognano/batches_consumed"] == 5


@pytest.mark.parametrize("frog,fail_at", [(True, None), (False, None), (True, "reset_prefix_cache"), (True, "broadcast")])
def test_refit_reuses_keep_path_and_releases_lock_on_failure(monkeypatch, frog, fail_at):
    cls = rl_trainer.TrainingActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = SimpleNamespace(algo=SimpleNamespace(frognano=SimpleNamespace(enable=frog)))
    actor._prefix_caching_enabled = True
    actor.vllm_engines = object()
    calls = []
    actor.vllm_lock = SimpleNamespace(
        acquire=_RemoteMethod(calls, "acquire"), release=_RemoteMethod(calls, "release")
    )
    monkeypatch.setattr(rl_trainer.ray, "get", lambda x: x)

    def record(name, kwargs=None):
        calls.append((name, (), kwargs or {}))
        if name == fail_at:
            raise RuntimeError("injected refit failure")

    monkeypatch.setattr(rl_trainer, "batch_vllm_engine_call", lambda _, name, **kw: record(name, kw))
    monkeypatch.setattr(BaseRLTrainer, "broadcast_to_vllm", lambda _: record("broadcast"))
    if fail_at:
        with pytest.raises(RuntimeError, match="injected"):
            actor.broadcast_to_vllm()
        assert "resume_generation" not in [name for name, _, _ in calls]
        assert calls[-1] == ("release", (), {})
    else:
        actor.broadcast_to_vllm()
        assert [name for name, _, _ in calls] == [
            "acquire", "pause_generation", "broadcast", "reset_prefix_cache", "resume_generation", "release"
        ]
        assert calls[1][2] == {}
        assert calls[-1] == ("release", (), {})


@pytest.mark.parametrize("updated", [False, True])
def test_sync_training_returns_slot_after_train_step(monkeypatch, updated):
    """The production consumer releases sync backpressure after update/refit or skip."""
    cls = rl_trainer.TrainingActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = SimpleNamespace(
        train=SimpleNamespace(force_sync_mode=True),
        algo=SimpleNamespace(frognano=SimpleNamespace(enable=False)),
    )
    events = []
    payloads = iter([([object()], {}, {}, 0.0, 0.0), "done"])
    actor.rollout_queue = SimpleNamespace(get=lambda **_: next(payloads))
    actor.rollout_slots = SimpleNamespace(put=lambda step, **_: events.append(("slot", step)))
    actor.batches_consumed = 1
    actor.wandb_logger = actor.tensorboard_logger = None
    actor.save_logs_and_checkpoints = lambda *_: None

    def train_step(samples, step):
        events.append(("train", step))
        if updated:
            actor.broadcast_to_vllm()
        return {}, step + int(updated)

    actor.train_step = train_step
    actor.broadcast_to_vllm = lambda: events.append(("refit", 4))
    actor.fit(global_step=4)

    expected = [("train", 4)]
    if updated:
        expected.append(("refit", 4))
    assert events == expected + [("slot", 4 + int(updated))]
