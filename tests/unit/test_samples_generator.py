# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from molt.agents.base import Trajectory
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.samples_generator import SamplesGenerator


def _sample(group_id):
    return SimpleNamespace(group_ids=[group_id])


def _repetition_sample(group_id, masked_tokens=0, rollout_id=None):
    return SimpleNamespace(
        group_ids=[group_id],
        rollout_ids=[rollout_id or group_id],
        info={"opd/repetition_drop_tokens": torch.tensor([masked_tokens])},
    )


def _source_sample(group_id, source, clipped=False, truncated=False, label=None):
    return SimpleNamespace(
        group_ids=[group_id],
        rollout_ids=[group_id],
        labels=[label if label is not None else {"molt_source": source}],
        info={"response_clip_ratio": torch.tensor([clipped])},
        truncated=torch.tensor([truncated]),
    )


def _prompt_loader(num_prompts):
    """A dataloader yielding one prompt per item, as (index, prompts, labels, images, tools)."""
    return [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(num_prompts)]


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('checkpoint_batch', [6, 7])
@pytest.mark.parametrize('task_count', [194, 64, 7])
def test_continuous_stream_stateful_loader_resume(monkeypatch, partial, checkpoint_batch, task_count):
    import copy
    import itertools
    from torchdata.stateful_dataloader import StatefulDataLoader
    from molt.utils.distributed_sampler import DistributedSampler

    args = SimpleNamespace(
        train=SimpleNamespace(continuous_prompt_stream=True, partial_rollout_enable=partial, force_sync_mode=not partial),
        rollout=SimpleNamespace(batch_size=32, vllm_generate_batch_size=64),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    sequence = itertools.count()
    monkeypatch.setattr(samples_generator.ray, 'wait', lambda refs, **_: ([refs[0]], refs[1:]))

    def make_generator():
        obj = SamplesGenerator.__new__(SamplesGenerator)
        obj.args = args
        dataset = _prompt_loader(task_count)
        # Production collate receives a batch of one; the replay path uses it too.
        obj.prompts_dataloader = StatefulDataLoader(dataset, batch_size=1,
            sampler=DistributedSampler(dataset, num_replicas=1, rank=0, seed=42), collate_fn=lambda rows: rows[0])
        obj._prompt_epoch = 0
        obj._dispatch_to_agent_runners = lambda prompts, labels, **_: [
            SimpleNamespace(group_ids=[next(sequence)], task=p) for p in prompts]
        obj._filter_group = lambda ref, *a, **kw: [ref]
        return obj

    original = make_generator()
    seen = []
    for _ in range(checkpoint_batch):
        batch, _, consumed, exhausted = original.generate_samples()
        seen.extend(s.task for s in batch)
        assert len(batch) == 32 and not exhausted
    loader_state = copy.deepcopy(original.prompts_dataloader.state_dict())
    generator_state = copy.deepcopy(original.state_dict())
    epoch = original._prompt_epoch
    # Pending work is represented by small integer pairs, never prompt bodies or Ray refs.
    assert all(isinstance(ep, int) and isinstance(offset, int)
               for ep, offset in generator_state['continuous_prompt_stream']['pending_prompts'])
    expected = []
    for _ in range(8):
        expected.extend(s.task for s in original.generate_samples()[0])

    restored = make_generator()
    restored.prompts_dataloader.load_state_dict(loader_state)
    restored.load_state_dict(generator_state)
    restored._prompt_epoch = epoch
    restored.prompts_dataloader.sampler.set_epoch(epoch)
    actual = []
    for _ in range(8):
        actual.extend(s.task for s in restored.generate_samples()[0])
    assert actual == expected
    assert restored._prompt_epoch == original._prompt_epoch
    assert restored._prompt_offset == original._prompt_offset
    assert len(set((seen + actual)[:task_count])) == task_count


def test_continuous_empty_dataset_fails_instead_of_spinning():
    obj = SamplesGenerator.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(train=SimpleNamespace(continuous_prompt_stream=True))
    obj.prompts_dataloader = []
    with pytest.raises(ValueError, match='nonempty'):
        obj.generate_samples()


@pytest.mark.parametrize('partial', [False, True])
def test_continuous_all_filtered_yields_control(monkeypatch, partial):
    from torchdata.stateful_dataloader import StatefulDataLoader
    from molt.utils.distributed_sampler import DistributedSampler

    obj = SamplesGenerator.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(train=SimpleNamespace(continuous_prompt_stream=True, partial_rollout_enable=partial),
        rollout=SimpleNamespace(batch_size=32, vllm_generate_batch_size=64),
        algo=SimpleNamespace(dynamic_filtering_enable=False))
    dataset = _prompt_loader(7)
    obj.prompts_dataloader = StatefulDataLoader(dataset, batch_size=1,
        sampler=DistributedSampler(dataset, num_replicas=1, rank=0), collate_fn=lambda rows: rows[0])
    obj._prompt_epoch = 0
    obj._dispatch_to_agent_runners = lambda prompts, *a, **kw: [object() for _ in prompts]
    obj._filter_group = lambda *a, **kw: []
    monkeypatch.setattr(samples_generator.ray, 'wait', lambda refs, **_: ([refs[0]], refs[1:]))
    batch, _, consumed, exhausted = obj.generate_samples()
    assert batch == [] and consumed == 96 and not exhausted
    assert obj.state_dict()['continuous_prompt_stream']['pending_prompts'] == []


@pytest.mark.parametrize('enabled', [False, True])
def test_continuous_resume_rejects_mode_change(enabled):
    obj = SamplesGenerator.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(train=SimpleNamespace(continuous_prompt_stream=enabled))
    state = {} if enabled else {'continuous_prompt_stream': {'offset': 0, 'pending_prompts': []}}
    with pytest.raises(ValueError, match='reset_dataloader_state'):
        obj.load_state_dict(state)


def test_explicit_eval_seed_is_stable_across_dispatch_order(monkeypatch):
    from molt.utils.evaluation import derive_seed

    obj = object.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(rollout=SimpleNamespace(n_samples_per_prompt=8))
    monkeypatch.setattr(samples_generator, 'needs_behavior_logprobs', lambda _: False)
    observed = []

    def dispatch(*args, **kwargs):
        observed.append((args[1]['task_id'], args[3].seed, args[4], args[5], kwargs['rollout_options']))

    obj.agent_runners = [SimpleNamespace(run_group=SimpleNamespace(remote=dispatch))]
    obj._rr = 0
    for tasks in [['a', 'b'], ['b', 'a']]:
        obj._dispatch_to_agent_runners(tasks, [{'task_id': t} for t in tasks], max_len=131072,
            max_turns=150, eval_seed=42, n_samples_per_prompt=1)
    assert observed[0] == observed[3] and observed[1] == observed[2]
    assert observed[0] == ('a', derive_seed(42, 'a'), 131072, 1, {'max_turns': 150, 'eval_seed': 42})


def test_truncation_policy_is_forwarded_to_agent_context(monkeypatch):
    obj = object.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(rollout=SimpleNamespace(n_samples_per_prompt=8),
        algo=SimpleNamespace(frognano=SimpleNamespace(enable=True, zero_reward_on_truncation=True)))
    monkeypatch.setattr(samples_generator, 'needs_behavior_logprobs', lambda _: False)
    calls = []
    obj.agent_runners = [SimpleNamespace(run_group=SimpleNamespace(remote=lambda *a, **k: calls.append(k)))]
    obj._rr = 0
    obj._dispatch_to_agent_runners(['p'], ['l'])
    assert calls[0]['rollout_options'] == {'zero_reward_on_truncation': True}


def test_repeated_think_close_policy_is_forwarded_only_for_training(monkeypatch):
    obj = object.__new__(SamplesGenerator)
    obj.args = SimpleNamespace(rollout=SimpleNamespace(n_samples_per_prompt=8),
        algo=SimpleNamespace(frognano=SimpleNamespace(enable=True, repeated_think_close_penalty=True)))
    monkeypatch.setattr(samples_generator, 'needs_behavior_logprobs', lambda _: False)
    calls = []
    obj.agent_runners = [SimpleNamespace(run_group=SimpleNamespace(remote=lambda *a, **k: calls.append(k)))]
    obj._rr = 0
    obj._dispatch_to_agent_runners(['p'], ['l'])
    obj._dispatch_to_agent_runners(['p'], ['l'], evaluation=True)
    obj._dispatch_to_agent_runners(['p'], ['l'], eval_seed=0)
    assert calls[0]['rollout_options'] == {'repeated_think_close_penalty': True}
    assert 'rollout_options' not in calls[1]
    assert calls[2]['rollout_options'] == {'eval_seed': 0}


def _wire_fake_vllm(generator, monkeypatch, to_sample):
    """Wire the streaming generator to an in-memory vLLM that finishes rollouts FIFO.

    Each dispatched prompt becomes one in-flight rollout handle tagged with its prompt
    string; ray.wait hands them back in dispatch order and ray.get turns a handle into
    the runner's result — a list of ``(light, drop_reason)`` (here one usable light that
    ``to_sample`` maps from the prompt tag).
    """
    generator._dispatch_to_agent_runners = lambda prompts, labels, images, **kw: [
        SimpleNamespace(group_id=prompt) for prompt in prompts
    ]
    monkeypatch.setattr(
        samples_generator.ray,
        "wait",
        lambda handles, num_returns=1, **_kwargs: ([handles[0]], list(handles[1:])),
    )
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(to_sample(handle.group_id), None)])


def test_generate_samples_returns_batch_as_rollouts_finish_and_keeps_pool_saturated(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        train=SimpleNamespace(partial_rollout_enable=True),
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, rollout_metrics, prompts_dispatched, exhausted = generator.generate_samples()

    # Returns exactly batch_size (3) finished groups, in completion (= dispatch) order.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    # Pool stays saturated: 5 dispatched up front, then one refill per completion →
    # 7 dispatched total, the 4 unclaimed rollouts stay in flight for the next call.
    assert prompts_dispatched == 7
    assert [handle.group_id for handle in generator._inflight_rollouts] == ["p3", "p4", "p5", "p6"]
    assert generator._finished_samples == []
    # No drops and no dynamic filtering → no rollout metrics emitted.
    assert rollout_metrics == {}
    assert exhausted is False


def test_generate_samples_emits_short_batch_when_dataloader_exhausted(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=4, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(2)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, _, prompts_dispatched, exhausted = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1"]
    assert prompts_dispatched == 2
    assert exhausted is True
    assert generator._inflight_rollouts == []

    samples, rollout_metrics, prompts_dispatched, exhausted = generator.generate_samples()
    assert samples == []
    assert rollout_metrics == {}
    assert prompts_dispatched == 0
    assert exhausted is True


def test_generate_samples_pool_persists_across_calls(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        train=SimpleNamespace(partial_rollout_enable=True),
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    second, _, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # The second batch is served from rollouts already in flight after the first call
    # (p3-p5) — vLLM never drained between steps — and the pool is topped back up.
    assert [sample.group_ids[0] for sample in second] == ["p3", "p4", "p5"]
    assert prompts_dispatched == 3  # only the 3 refills, not a fresh batch of 5
    assert [handle.group_id for handle in generator._inflight_rollouts] == ["p6", "p7", "p8", "p9"]


def test_generator_keeps_no_checkpoint_state_and_resumes_from_dataloader(monkeypatch):
    """The in-flight pool is intentionally NOT persisted.

    Persisting the in-flight (prompt, label, images) payloads bloated checkpoints
    ~1000x (22-78 MB vs ~7 KB) and crashed the driver on resume, so the generator
    is stateless across checkpoints: state_dict() is empty and load_state_dict is a
    no-op tolerant of None/{}. The StatefulDataLoader cursor already points past the
    in-flight prefetch, so on resume those few prompts are skipped (a bounded loss,
    negligible for multi-epoch RL) rather than redispatched.
    """
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        train=SimpleNamespace(partial_rollout_enable=True),
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # p3-p6 are in flight at the checkpoint; the generator carries no state for them.
    assert generator.state_dict() == {}

    restored = object.__new__(SamplesGenerator)
    restored.args = generator.args
    # The StatefulDataLoader cursor in the checkpoint already points past the
    # prefetched prompts (p0-p6 were read), so resume starts at p7.
    restored.prompts_dataloader = [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(7, 10)]
    _wire_fake_vllm(restored, monkeypatch, _sample)
    restored.load_state_dict(None)  # tolerate a missing payload
    restored.load_state_dict({})  # and an empty one

    second, _, newly_dispatched, _ = restored.generate_samples()
    # Resume continues from the dataloader cursor; the in-flight p3-p6 are not retrained.
    assert [sample.group_ids[0] for sample in second] == ["p7", "p8", "p9"]
    assert newly_dispatched == 3


def test_generate_samples_drops_filtered_groups_and_refills_their_slots(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=True, dynamic_filtering_range=(0.0, 1.0)),
    )
    generator.prompts_dataloader = _prompt_loader(10)

    # p1's mean score (1.0) sits on the boundary of the open range (0, 1) → filtered out.
    group_score = {"p0": 0.5, "p1": 1.0, "p2": 0.5, "p3": 0.5}

    def scored_sample(group_id):
        return SimpleNamespace(group_ids=[group_id], scores=[torch.tensor(group_score[group_id])])

    _wire_fake_vllm(generator, monkeypatch, scored_sample)

    samples, rollout_metrics, prompts_dispatched, _ = generator.generate_samples()

    # p1 is dropped; p2 (refilled into p1's freed slot) completes the batch.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2"]
    assert prompts_dispatched == 3  # Only p2 replaces the dropped p1; no next-batch prefetch.
    assert rollout_metrics["dynamic_filtering_pass_rate"] == 2 / 3 * 100
    # The filtered group is tallied by reason for observability.
    assert rollout_metrics["rollout/dropped/dynamic_filter"] == 1.0
    assert rollout_metrics["rollout/dropped/total"] == 1.0


def test_filter_group_drops_all_segments_when_one_rollout_has_confirmed_repetition(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    samples = [
        _repetition_sample("prompt", rollout_id="clean"),
        _repetition_sample("prompt", masked_tokens=64, rollout_id="repeated"),
        _repetition_sample("prompt", rollout_id="repeated"),
    ]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(sample, None) for sample in samples])
    drop_counts = defaultdict(int)

    kept = generator._filter_group(
        object(), False, drop_counts, drop_repetitive_groups=True
    )

    assert kept == []
    assert dict(drop_counts) == {"opd_topk_repetitive_group": 3}


def test_filter_group_keeps_disabled_or_subthreshold_repetition(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    severe = [_repetition_sample("prompt", masked_tokens=64)]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(severe[0], None)])

    assert generator._filter_group(object(), False, defaultdict(int)) == severe

    subthreshold = [_repetition_sample("prompt", masked_tokens=0)]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(subthreshold[0], None)])
    assert (
        generator._filter_group(
            object(), False, defaultdict(int), drop_repetitive_groups=True
        )
        == subthreshold
    )


@pytest.mark.parametrize(
    ("samples", "drop_reason"),
    [
        (
            [_source_sample("context", "deepseek_v4", clipped=True)],
            "deepseek_context_clipped_group",
        ),
        (
            [
                _source_sample("generation", "deepseek_v4"),
                _source_sample("generation", "deepseek_v4", truncated=True),
            ],
            "deepseek_generation_truncated_group",
        ),
        (
            [
                _source_sample(
                    "raw-meta",
                    None,
                    truncated=True,
                    label={"teacher_model": "DeepSeek-V4-Flash"},
                )
            ],
            "deepseek_generation_truncated_group",
        ),
    ],
)
def test_filter_group_drops_truncated_deepseek(monkeypatch, samples, drop_reason):
    generator = object.__new__(SamplesGenerator)
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(sample, None) for sample in samples])
    drop_counts = defaultdict(int)

    assert (
        generator._filter_group(
            object(),
            False,
            drop_counts,
            drop_truncated_deepseek_groups=True,
        )
        == []
    )
    assert dict(drop_counts) == {drop_reason: len(samples)}


def test_filter_group_keeps_truncated_hermes(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    hermes = [_source_sample("hermes", "hermes_trajectory", clipped=True, truncated=True)]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(hermes[0], None)])

    assert (
        generator._filter_group(
            object(),
            False,
            defaultdict(int),
            drop_truncated_deepseek_groups=True,
        )
        == hermes
    )


@pytest.mark.parametrize("opd_mode", ["full_vocab_reverse_kl", "sampled"])
def test_generate_samples_backfills_repetitive_prompt_groups(monkeypatch, opd_mode):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(
            dynamic_filtering_enable=False,
            advantage=SimpleNamespace(
                opd_mode=opd_mode,
                opd_top_k=0,
                opd_topk_drop_repetitive_groups=True,
            ),
        ),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)

    def sample_for_prompt(group_id):
        return _repetition_sample(group_id, masked_tokens=64 if group_id == "p1" else 0)

    _wire_fake_vllm(generator, monkeypatch, sample_for_prompt)

    samples, rollout_metrics, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2"]
    assert prompts_dispatched == 3  # Replace the dropped group without prefetching the next batch.
    assert generator._inflight_rollouts == []
    assert rollout_metrics["rollout/dropped/opd_topk_repetitive_group"] == 1.0
    assert rollout_metrics["rollout/dropped/total"] == 1.0


def test_generate_samples_backfills_generation_truncated_deepseek(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(
            dynamic_filtering_enable=False,
            advantage=SimpleNamespace(opd_topk_drop_repetitive_groups=False),
        ),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)

    def sample_for_prompt(group_id):
        return _source_sample(
            group_id,
            "deepseek_v4",
            truncated=group_id == "p1",
        )

    _wire_fake_vllm(generator, monkeypatch, sample_for_prompt)

    samples, rollout_metrics, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2"]
    assert prompts_dispatched == 3  # Replace the dropped group without prefetching the next batch.
    assert generator._inflight_rollouts == []
    assert rollout_metrics["rollout/dropped/deepseek_generation_truncated_group"] == 1.0
    assert rollout_metrics["rollout/dropped/total"] == 1.0


def test_eval_batch_keeps_filtered_training_groups(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    samples_by_prompt = {
        "p0": _repetition_sample("p0", masked_tokens=64),
        "p1": _source_sample("p1", "deepseek_v4", clipped=True),
        "p2": _source_sample("p2", "deepseek_v4", truncated=True),
    }
    _wire_fake_vllm(generator, monkeypatch, samples_by_prompt.__getitem__)

    samples, prompts_consumed, exhausted = generator._generate_batch(
        iter(_prompt_loader(3)), 3, dynamic_filtering=False
    )

    assert samples == list(samples_by_prompt.values())
    assert prompts_consumed == 3
    assert exhausted is False


def test_dynamic_filtering_counts_compaction_segments_once_per_rollout(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=2),
        algo=SimpleNamespace(dynamic_filtering_range=(0.4, 0.6)),
    )
    samples = [
        SimpleNamespace(rollout_ids=[rollout_id], scores=torch.tensor([score]))
        for rollout_id, score in [("a", 1.0), ("a", 1.0), ("a", 1.0), ("b", 0.0)]
    ]
    # run_group now builds each response into a (light Experience, drop_reason) on the runner;
    # _filter_group just unpacks and applies the DAPO group filter.
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(sample, None) for sample in samples])
    score_stats = defaultdict(float)

    kept = generator._filter_group(object(), True, defaultdict(int), score_stats=score_stats)

    assert kept == samples
    assert dict(score_stats) == {"score_sum": 1.0, "score_n": 2, "groups": 1.0, "all_pass": 0.0, "all_fail": 0.0}


def test_presence_turn_ids_keep_masked_prefix_and_reset_between_adjacent_requests():
    trajectory = Trajectory(
        prompt="p", label="l", images=None, observation_text="",
        observation_tokens=[9, 5, 5, 5, 1, 8, 5, 5, 4],
        action_ranges=[(1, 3), (3, 5), (6, 9)],
        off_policy_action_lens=[1, 0, 0],
        rollout_log_probs=[0.0] * 9, reward=1.0, scores=1.0,
    )
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        trajectory, set(), 8, record_presence_turn_ids=True,
    )

    assert drop_reason is None
    assert experience.presence_turn_ids.tolist() == [[1, 1, 2, 2, 0, 3, 3]]
    assert experience.action_mask.tolist() == [[False, True, True, True, False, True, True]]
    assert experience.sequences[:, 1:].tolist() == [[5, 5, 5, 1, 8, 5, 5]]


def test_process_response_counts_only_action_tokens_for_multiturn_lengths():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=list(range(8)),
            action_ranges=[(2, 4), (6, 7)],
            rollout_log_probs=[float(i) for i in range(8)],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert drop_reason is None
    assert experience.response_length.item() == 3
    assert experience.action_mask.sum().item() == 3
    torch.testing.assert_close(
        experience.action_mask,
        torch.tensor([[False, True, True, False, False, True, False]]),
    )
    torch.testing.assert_close(
        experience.rollout_log_probs,
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]),
    )
    assert "opd/repetition_rate" not in experience.info


def test_process_response_scores_repeated_ngrams_only_within_trainable_action_spans():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[7, 10, 11, 99, 10, 11, 10, 11, 10, 11],
            action_ranges=[(1, 3), (4, 10)],
            off_policy_action_lens=[0, 2],
            rollout_log_probs=[0.0] * 10,
            reward=0.0,
            scores=0.0,
        ),
        media_ids=set(),
        truncate_length=8,
        opd_repetition_ngram_size=2,
    )

    assert drop_reason is None
    # The two legal spans are [10, 11] and [10, 11]. Prompt/feedback, the stale
    # leading pair, the clipped suffix, and a synthetic n-gram across the gap do not count.
    torch.testing.assert_close(experience.info["opd/repetition_rate"], torch.tensor([0.5]))
    torch.testing.assert_close(experience.info["opd/repetition_first_onset"], torch.tensor([0]))
    torch.testing.assert_close(
        experience.info["opd/repetition_onset_detected"], torch.tensor([False])
    )


def test_process_response_masks_only_confirmed_later_repeat_run():
    tokens = [0, 1, 2, 3, 4, 1, 2, 3, 4, 9, 8, 7]
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=tokens,
            action_ranges=[(1, len(tokens))],
            rollout_log_probs=[0.0] * len(tokens),
        ),
        media_ids=set(),
        truncate_length=len(tokens),
        opd_repetition_ngram_size=2,
        opd_topk_repetition_min_tokens=4,
    )

    assert drop_reason is None
    expected = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.bool)
    torch.testing.assert_close(experience.opd_topk_loss_mask, expected)
    assert torch.equal(experience.action_mask, torch.ones_like(expected))
    torch.testing.assert_close(
        experience.info["opd/topk_repetition_masked_tokens"], torch.tensor([4])
    )
    torch.testing.assert_close(
        experience.info["opd/repetition_drop_tokens"], torch.tensor([4])
    )
    torch.testing.assert_close(
        experience.info["opd/topk_repetition_masked_rate"], torch.tensor([4 / 11])
    )
    torch.testing.assert_close(experience.info["opd/repetition_first_onset"], torch.tensor([4]))
    torch.testing.assert_close(
        experience.info["opd/repetition_onset_detected"], torch.tensor([True])
    )


def test_process_response_drops_sampled_repetition_without_masking_loss():
    tokens = [0, 1, 2, 3, 4, 1, 2, 3, 4, 9, 8, 7]
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=tokens,
            action_ranges=[(1, len(tokens))],
            rollout_log_probs=[0.0] * len(tokens),
        ),
        media_ids=set(),
        truncate_length=len(tokens),
        opd_repetition_ngram_size=2,
        opd_topk_repetition_min_tokens=4,
        enable_repetition_loss_mask=False,
    )

    assert drop_reason is None
    assert experience.opd_topk_loss_mask is None
    assert torch.equal(experience.action_mask, torch.ones_like(experience.action_mask))
    torch.testing.assert_close(
        experience.info["opd/repetition_drop_tokens"], torch.tensor([4])
    )
    assert "opd/topk_repetition_masked_tokens" not in experience.info


def test_process_response_keeps_short_and_cross_span_repeats_trainable():
    tokens = [0, 1, 2, 3, 4, 1, 2, 3, 4, 99, 1, 2, 3, 4]
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=tokens,
            action_ranges=[(1, 9), (10, 14)],
            rollout_log_probs=[0.0] * len(tokens),
        ),
        media_ids=set(),
        truncate_length=len(tokens),
        opd_repetition_ngram_size=2,
        opd_topk_repetition_min_tokens=5,
    )

    assert drop_reason is None
    assert torch.equal(experience.opd_topk_loss_mask, experience.action_mask)
    torch.testing.assert_close(
        experience.info["opd/topk_repetition_masked_tokens"], torch.tensor([0])
    )
    torch.testing.assert_close(experience.info["opd/repetition_first_onset"], torch.tensor([4]))
    torch.testing.assert_close(
        experience.info["opd/repetition_onset_detected"], torch.tensor([True])
    )


def test_process_response_masks_periodic_overlap_after_first_ngram():
    tokens = [0] + [7] * 8
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=tokens,
            action_ranges=[(1, len(tokens))],
            rollout_log_probs=[0.0] * len(tokens),
        ),
        media_ids=set(),
        truncate_length=len(tokens),
        opd_repetition_ngram_size=2,
        opd_topk_repetition_min_tokens=4,
    )

    assert drop_reason is None
    torch.testing.assert_close(
        experience.opd_topk_loss_mask,
        torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool),
    )
    torch.testing.assert_close(experience.info["opd/repetition_first_onset"], torch.tensor([2]))
    torch.testing.assert_close(
        experience.info["opd/repetition_onset_detected"], torch.tensor([True])
    )


def test_process_response_records_onset_without_enabling_a_loss_mask():
    tokens = [0, 1, 2, 3, 1, 2, 3]
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=tokens,
            action_ranges=[(1, len(tokens))],
            rollout_log_probs=[0.0] * len(tokens),
        ),
        media_ids=set(),
        truncate_length=len(tokens),
        opd_repetition_ngram_size=2,
        opd_topk_repetition_min_tokens=0,
    )

    assert drop_reason is None
    assert experience.opd_topk_loss_mask is None
    torch.testing.assert_close(experience.info["opd/repetition_first_onset"], torch.tensor([3]))
    torch.testing.assert_close(
        experience.info["opd/repetition_onset_detected"], torch.tensor([True])
    )


def test_process_response_rejects_action_ranges_outside_trajectory():
    with pytest.raises(ValueError, match="Invalid action range"):
        SamplesGenerator._process_response_into_experience(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=[0, 1, 2],
                action_ranges=[(2, 4)],
                rollout_log_probs=[0.0, 0.0, 0.0],
                reward=1.0,
                scores=1.0,
            ),
            media_ids=set(),
            truncate_length=8,
        )


def test_process_response_skips_misaligned_rollout_logprobs():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[0, 1, 2],
            action_ranges=[(1, 3)],
            rollout_log_probs=[0.0, 0.0],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert experience is None
    assert drop_reason == "logprob_misalign"


def test_warm_resume_state_dict_materializes_lazy_samples(tmp_path, monkeypatch):
    """Under distributed rollout every finished sample is offloaded (heavy_ref set). state_dict()
    must MATERIALIZE a local copy (copy + reload) so the warm buffer survives a runner restart,
    while leaving the originals lazy so the current step still ships them cheaply."""
    import os

    from molt.trainer.algorithm import experience as exp_mod
    from molt.trainer.algorithm.experience import Experience

    # Fake Ray object store so offload()/reload() work without a live Ray.
    store, counter = {}, {"n": 0}

    def fake_put(obj):
        counter["n"] += 1
        key = f"ref{counter['n']}"
        store[key] = obj
        return key

    monkeypatch.setattr(exp_mod.ray, "put", fake_put)
    monkeypatch.setattr(exp_mod.ray, "get", lambda ref: store[ref])

    # A finished-but-untrained sample, offloaded (lazy) exactly as the runner leaves it.
    e = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        rewards=torch.tensor([1.0]),
        group_ids=["g0"],
        rollout_ids=["r0"],
    )
    e.offload()
    assert e.heavy_ref is not None and e.sequences is None  # lazy: heavy tensors in the store

    gen = object.__new__(SamplesGenerator)
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=True, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [e]

    sd = gen.state_dict()
    assert sd.get("buffer_file") and os.path.exists(sd["buffer_file"])
    # Original stays lazy — materialization happened on a copy, not in place.
    assert e.heavy_ref is not None and e.sequences is None

    # A fresh generator (post-restart) restores the untrained tail as fully-local Experiences.
    gen2 = object.__new__(SamplesGenerator)
    gen2.args = gen.args
    gen2.load_state_dict(sd)
    restored = gen2._resumed_samples
    assert len(restored) == 1
    assert restored[0].heavy_ref is None  # local, not a dead handle
    assert torch.equal(restored[0].sequences, torch.tensor([[1, 2, 3]]))
    assert restored[0].group_ids == ["g0"]


def test_warm_resume_state_dict_noop_when_disabled(tmp_path):
    """The flag gates the whole feature: with warm_resume_rollouts off, no file is written."""
    gen = object.__new__(SamplesGenerator)
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=False, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [SimpleNamespace(group_ids=["g0"], heavy_ref=None)]
    assert gen.state_dict() == {}


@pytest.mark.parametrize('count,capacity,n_samples', [(0, 3, 1), (1, 4, 1), (9, 3, 1), (6, 2, 3), (4, 1, 1)])
def test_eval_continuous_refills_slow_tail_and_preserves_dataset(monkeypatch, count, capacity, n_samples):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(eval=SimpleNamespace(max_inflight_prompts=capacity))
    generator.eval_dataloader = _prompt_loader(count)
    training_pending = [object()]
    generator._inflight_rollouts = training_pending
    dispatched, finished, occupancies = [], [], []
    def dispatch(prompts, labels, images, tools, **kwargs):
        assert kwargs['n_samples_per_prompt'] == n_samples
        assert len(prompts) == len(labels) == len(images) == len(tools)
        dispatched.extend(prompts)
        return prompts
    def wait(pending, **kwargs):
        occupancies.append(len(pending))
        # Keep p0 blocked until all other work has completed.
        ref = next((p for p in pending if p != 'p0'), pending[0])
        if ref == 'p0' and capacity > 1:
            assert len(dispatched) == count
        finished.append(ref)
        return [ref], [p for p in pending if p != ref]
    generator._dispatch_to_agent_runners = dispatch
    monkeypatch.setattr(samples_generator.ray, 'wait', wait)
    monkeypatch.setattr(samples_generator.ray, 'get', lambda p: (
        [(None, 'infra_error')] if p == 'p2' else [(SimpleNamespace(group_ids=[p], rollout_ids=[f'{p}-{i}']), None) for i in range(n_samples)]
    ))
    for _ in range(2):
        dispatched.clear();finished.clear()
        result = generator.generate_eval_samples(n_samples_per_prompt=n_samples)
        assert dispatched == [f'p{i}' for i in range(count)]
        assert set(finished) == set(dispatched) and len(finished) == count
        assert len(result) == (count - int(count > 2)) * n_samples
        assert all(s.group_ids[0] != 'p2' for s in result)
        assert generator._inflight_rollouts is training_pending
        assert generator.last_eval_summary['dispatched'] == count
        assert generator.last_eval_summary['completed'] == count
        assert generator.last_eval_summary['valid_groups'] == count - int(count > 2)
        assert generator.last_eval_summary['dropped_groups'] == int(count > 2)
    assert not occupancies or max(occupancies) <= capacity


def test_eval_continuous_cancels_pending_after_actor_failure(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(eval=SimpleNamespace(max_inflight_prompts=3))
    generator.eval_dataloader = _prompt_loader(8)
    generator._dispatch_to_agent_runners = lambda prompts, *args, **kwargs: prompts
    monkeypatch.setattr(samples_generator.ray, 'wait', lambda refs, **kw: ([refs[0]], refs[1:]))
    def fail(ref): raise RuntimeError('actor crashed')
    monkeypatch.setattr(samples_generator.ray, 'get', fail)
    cancelled = []
    monkeypatch.setattr(samples_generator.ray, 'cancel', lambda ref, **kw: cancelled.append(ref))
    with pytest.raises(RuntimeError, match='actor crashed'):
        generator.generate_eval_samples()
    assert cancelled == ['p1', 'p2']


@pytest.mark.parametrize('capacity', [0, -1])
def test_eval_continuous_rejects_invalid_capacity(capacity):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(eval=SimpleNamespace(max_inflight_prompts=capacity))
    with pytest.raises(ValueError, match='positive'):
        generator.generate_eval_samples()


def test_eval_legacy_path_remains_default():
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(eval=SimpleNamespace(), rollout=SimpleNamespace(batch_size=32))
    generator.eval_dataloader = _prompt_loader(1)
    calls = []
    def batch(**kwargs):
        calls.append(kwargs)
        return ['legacy'], 1, True
    generator._generate_batch = batch
    assert generator.generate_eval_samples() == ['legacy']
    assert calls[0]['num_prompts'] == 32 and calls[0]['dynamic_filtering'] is False


@pytest.mark.parametrize("overrides,expected_min_tokens", [({}, 1), ({"min_new_tokens": 0}, 0)])
def test_frognano_sampling_preserves_min_tokens_and_requests_logprobs(monkeypatch, overrides, expected_min_tokens):
    from types import SimpleNamespace
    import molt.trainer.rollout.samples_generator as module

    generator = SamplesGenerator.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        actor=SimpleNamespace(loss_mode="dppo"),
        algo=SimpleNamespace(
            frognano=SimpleNamespace(enable=True), advantage=SimpleNamespace(is_correction_level="off")
        ),
        rollout=SimpleNamespace(n_samples_per_prompt=8),
    )
    generator._rr = 0
    captured = []
    generator.agent_runners = [SimpleNamespace(run_group=SimpleNamespace(remote=lambda *a, **kw: captured.append(a)))]
    monkeypatch.setattr(module, "SamplingParams", lambda **kw: SimpleNamespace(**kw))
    generator._dispatch_to_agent_runners(
        ["prompt"], ["label"], max_new_tokens=16, **overrides
    )
    sampling = captured[0][3]
    assert sampling.min_tokens == expected_min_tokens and sampling.logprobs == 1
    assert sampling.top_k == -1 and sampling.top_p == sampling.temperature == 1.0


@pytest.mark.parametrize("capacity", [1, 3, 5])
@pytest.mark.parametrize("force_sync", [False, True])
@pytest.mark.parametrize("slow_first", [False, True])
def test_nonpartial_batches_drain_before_next_dispatch(monkeypatch, capacity, force_sync, slow_first):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        train=SimpleNamespace(partial_rollout_enable=False, force_sync_mode=force_sync),
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=capacity),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
    )
    generator.prompts_dataloader = _prompt_loader(8)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    if slow_first:
        # The first submitted group always finishes last, exercising slow-tail handling.
        monkeypatch.setattr(samples_generator.ray, "wait",
                            lambda handles, **kwargs: ([handles[-1]], list(handles[:-1])))
    seen = []
    for expected_count in (3, 3, 2):
        samples, _, dispatched, _ = generator.generate_samples()
        assert len(samples) == dispatched == expected_count
        assert generator._inflight_rollouts == []
        assert generator._finished_samples == []
        seen.extend(s.group_ids[0] for s in samples)
    assert sorted(seen) == [f"p{i}" for i in range(8)]
    assert generator.generate_samples() == ([], {}, 0, True)


@pytest.mark.parametrize("capacity", [1, 3, 5])
@pytest.mark.parametrize("drop_all", [False, True])
@pytest.mark.parametrize("slow_first", [False, True])
def test_sync_attempt_budget_does_not_replace_dropped_groups(monkeypatch, capacity, drop_all, slow_first):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        train=SimpleNamespace(partial_rollout_enable=False, force_sync_mode=True),
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=capacity),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(8)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    dropped = {"p0", "p1", "p2"} if drop_all else {"p1"}
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: (
        [(None, "frognano_invalid_group")] if handle.group_id in dropped
        else [(_sample(handle.group_id), None)]
    ))
    if slow_first:
        monkeypatch.setattr(samples_generator.ray, "wait",
                            lambda handles, **kwargs: ([handles[-1]], list(handles[:-1])))
    samples, metrics, dispatched, exhausted = generator.generate_samples()
    assert dispatched == 3 and not exhausted
    assert {s.group_ids[0] for s in samples} == {"p0", "p1", "p2"} - dropped
    assert metrics["rollout/dropped/frognano_invalid_group"] == len(dropped)
    assert not generator._inflight_rollouts and not generator._finished_samples
    samples, _, dispatched, exhausted = generator.generate_samples()
    assert dispatched == 3 and not exhausted
    assert {s.group_ids[0] for s in samples} == {"p3", "p4", "p5"}
    samples, _, dispatched, exhausted = generator.generate_samples()
    assert dispatched == 2 and exhausted
    assert {s.group_ids[0] for s in samples} == {"p6", "p7"}
    assert generator.generate_samples() == ([], {}, 0, True)
