"""Validate production argparse defaults without allocating Ray or GPU actors."""

import ast
import sys
from pathlib import Path

import pytest


def parse_recipe(monkeypatch, tmp_path, extra=(), *, asynchronous=False):
    path = Path(__file__).parents[2] / "molt/cli/train_rl_ray.py"
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "train":
            node.body = ast.parse("global parsed_args\nparsed_args = args").body
    argv = [
        str(path),
        "--actor.model_name_or_path",
        "Qwen/Qwen3.5-4B",
        "--vllm.num_engines",
        "1",
        "--rollout.n_samples_per_prompt",
        "2",
        "--data.prompt_dataset",
        "test-data",
        "--train.agent_path",
        "test-agent",
        "--actor.loss_mode",
        "dppo",
        "--algo.frognano.enable",
        "--algo.frognano.smoke_test",
        "--algo.advantage.estimator",
        "grpo",
        "--algo.advantage.is_correction_level",
        "off",
        "--algo.kl.init_coef",
        "0",
        "--train.max_epochs",
        "1",
        "--train.force_sync_mode",
        "--rollout.temperature",
        "1",
        "--rollout.top_p",
        "1",
        "--fsdp.attn_implementation",
        "te",
        "--ckpt.output_dir",
        str(tmp_path / "hf"),
        *extra,
    ]
    if asynchronous:
        argv.remove("--train.force_sync_mode")
    monkeypatch.setattr(sys, "argv", argv)
    namespace = {"__name__": "__main__"}
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace["parsed_args"]


def test_real_cli_profile_defaults(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path)
    assert not args.train.continuous_prompt_stream
    assert args.reward.clip_range is None
    assert args.actor.dppo.delta == 0.2 and args.actor.dppo.clip_ratio_c == 3
    assert args.algo.advantage.grpo_epsilon == 1e-6
    assert args.train.pad_partial_rollout_batch
    assert not hasattr(args.train, "max_policy_lag")
    assert not (tmp_path / "frognano-manifest.json").exists()
    assert args.algo.frognano.zero_reward_on_truncation


def test_continuous_stream_cli(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, [
        '--train.continuous_prompt_stream', '--train.max_steps', '100', '--train.num_episodes', '1'])
    assert args.train.continuous_prompt_stream and args.train.max_steps == 100
    args = parse_recipe(monkeypatch, tmp_path, [
        '--train.continuous_prompt_stream', '--no-train.continuous_prompt_stream'])
    assert not args.train.continuous_prompt_stream


def test_independent_hf_save_steps_cli(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, ['--ckpt.save_steps', '30', '--ckpt.hf_save_steps', '20',
        '--ckpt.max_num', '6', '--ckpt.dcp_max_num', '4'])
    assert args.ckpt.save_steps == 30 and args.ckpt.hf_save_steps == 20 and not args.ckpt.save_hf
    assert args.ckpt.max_num == 6 and args.ckpt.dcp_max_num == 4
    assert parse_recipe(monkeypatch, tmp_path).ckpt.hf_save_steps == -1


@pytest.mark.parametrize('extra', [
    ['--ckpt.hf_save_steps', '0'], ['--ckpt.hf_save_steps', '-2'],
    ['--ckpt.hf_save_steps', '20', '--ckpt.save_hf'],
])
def test_invalid_hf_cadence_cli(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='hf_save_steps'):
        parse_recipe(monkeypatch, tmp_path, extra)


@pytest.mark.parametrize('extra', [[], ['--train.max_steps', '0'], ['--train.max_steps', '-1']])
def test_continuous_stream_requires_step_limit(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='positive'):
        parse_recipe(monkeypatch, tmp_path, ['--train.continuous_prompt_stream', *extra])


@pytest.mark.parametrize('extra', [
    ['--eval.at_episode_end', '--eval.dataset', 'fixture'],
    ['--ckpt.save_hf_at_episode_end'],
    ['--train.drop_last_rollout_batch'],
    ['--train.rollout_replay_dir', '/tmp/fixture'],
    ['--ckpt.warm_resume_rollouts'],
])
def test_continuous_stream_rejects_conflicts(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='continuous_prompt_stream is incompatible|warm resume is not supported'):
        parse_recipe(monkeypatch, tmp_path, [
            '--train.continuous_prompt_stream', '--train.max_steps', '100', *extra])


def test_truncation_cli_and_checkpoint_policy(monkeypatch, tmp_path):
    from molt.trainer.algorithm.frognano import recipe_state
    from molt.trainer.rl_trainer import BaseRLTrainer
    flag = '--algo.frognano.zero_reward_on_truncation'
    old = parse_recipe(monkeypatch, tmp_path, ['--no-algo.frognano.zero_reward_on_truncation'])
    new = parse_recipe(monkeypatch, tmp_path)
    assert parse_recipe(monkeypatch, tmp_path, [flag]).algo.frognano.zero_reward_on_truncation
    assert new.algo.frognano.zero_reward_on_truncation
    assert not parse_recipe(monkeypatch, tmp_path, [flag, '--no-algo.frognano.zero_reward_on_truncation']).algo.frognano.zero_reward_on_truncation
    assert 'zero_reward_on_truncation' not in recipe_state(old)
    assert recipe_state(new)['zero_reward_on_truncation'] is True
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = new
    with pytest.raises(ValueError, match='recipe differs'):
        trainer.restore_frognano_state(dict(global_step=1, batches_consumed=1, frognano_recipe=recipe_state(old)))


def test_repeated_think_close_cli_and_checkpoint_policy(monkeypatch, tmp_path):
    from molt.trainer.algorithm.frognano import recipe_state
    from molt.trainer.rl_trainer import BaseRLTrainer

    flag = '--algo.frognano.repeated_think_close_penalty'
    args = parse_recipe(monkeypatch, tmp_path, ['--algo.frognano.zero_reward_on_truncation', flag])
    assert args.algo.frognano.repeated_think_close_penalty
    assert not args.algo.frognano.zero_reward_on_truncation
    state = recipe_state(args)
    assert state['repeated_think_close_penalty'] is True
    assert state['repeated_think_close_discount'] == 0.1
    del state['repeated_think_close_discount']
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = args
    with pytest.raises(ValueError, match='recipe differs'):
        trainer.restore_frognano_state(dict(global_step=1, batches_consumed=1, frognano_recipe=state))
    disabled = parse_recipe(monkeypatch, tmp_path, [flag, '--no-algo.frognano.repeated_think_close_penalty'])
    assert not disabled.algo.frognano.repeated_think_close_penalty
    assert disabled.algo.frognano.zero_reward_on_truncation
    assert 'repeated_think_close_penalty' not in recipe_state(disabled)
    with pytest.raises(ValueError, match='disable length_penalty_enable'):
        parse_recipe(monkeypatch, tmp_path, [flag, '--algo.frognano.length_penalty_enable'])


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--actor.dual_clip", "10"], "dual_clip"),
        (["--algo.advantage.is_correction_level", "token"], "IS"),
        (["--train.max_epochs", "2"], "one epoch"),
        (["--algo.frognano.length_penalty_enable"], "length_alpha"),
        (["--reward.clip_range", "0", "1"], "filtering"),
        (["--rollout.top_p", ".9"], "top_p"),
    ],
)
def test_real_cli_conflicts(monkeypatch, tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        parse_recipe(monkeypatch, tmp_path, extra)


def test_final_eval_cli_config(monkeypatch, tmp_path):
    output = str(tmp_path / 'eval/final')
    args = parse_recipe(monkeypatch, tmp_path, ['--eval.dataset', 'verified.jsonl', '--eval.eval_at_end',
                                              '--eval.final_output_dir', output], asynchronous=True)
    assert args.eval.eval_at_end and args.eval.final_output_dir == output


def test_episode_eval_cli_and_override(monkeypatch, tmp_path):
    extra = ['--eval.dataset', 'verified', '--eval.at_episode_end', '--train.num_episodes', '3',
             '--train.max_steps', '30', '--eval.steps', '-1', '--eval.eval_at_start']
    args = parse_recipe(monkeypatch, tmp_path, extra, asynchronous=True)
    assert args.eval.at_episode_end and args.eval.steps == -1 and args.eval.eval_at_start
    assert args.train.num_episodes == 3 and args.train.max_epochs == 1
    assert not parse_recipe(monkeypatch, tmp_path, [*extra, '--no-eval.at_episode_end']).eval.at_episode_end
    assert not parse_recipe(monkeypatch, tmp_path).eval.at_episode_end


@pytest.mark.parametrize('extra', [[], ['--eval.dataset', 'verified', '--eval.eval_only']])
def test_episode_eval_requires_training_and_dataset(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='at_episode_end requires'):
        parse_recipe(monkeypatch, tmp_path, ['--eval.at_episode_end', *extra])


def test_episode_count_must_be_positive(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='num_episodes must be positive'):
        parse_recipe(monkeypatch, tmp_path, ['--train.num_episodes', '0'])


def test_independent_eval_cli_budget_and_seeds(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, ['--data.max_len', '65536', '--eval.dataset', 'verified',
        '--eval.max_len', '131072', '--eval.max_turns', '150', '--eval.temperature', '.6',
        '--eval.seeds', '42', '43', '44', '--eval.pass_k', '1', '--eval.n_samples_per_prompt', '1'])
    assert args.eval.max_len == 131072 and args.data.max_len == 65536
    assert args.eval.max_turns == 150 and args.eval.temperature == .6
    assert args.eval.seeds == [42, 43, 44]


def test_auto_checkpoint_metric_prefers_seed_mean():
    from types import SimpleNamespace
    from molt.trainer.rl_trainer import BaseRLTrainer

    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = SimpleNamespace(eval=SimpleNamespace(execution='sync'))
    trainer.best_eval_metric_key, trainer.best_eval_metric_value = '', 1.
    trainer.save_best_checkpoint({'eval_seed_42_z_pass1': .9, 'eval_z_pass1': .5}, 9)
    assert trainer.best_eval_metric_key == 'eval_z_pass1'
    assert trainer._latest_eval_metric_value == .5


@pytest.mark.parametrize('extra', [['--eval.seeds', '42', '42'], ['--eval.max_len', '0']])
def test_invalid_independent_eval_cli_fails_before_training(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='--eval.'):
        parse_recipe(monkeypatch, tmp_path, extra)


@pytest.mark.parametrize('extra', [[], ['--eval.dataset', 'verified', '--ckpt.disable_final_save'],
                                  ['--eval.dataset', 'verified', '--eval.eval_only']])
def test_final_eval_cli_requires_training_dataset_and_export(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='final HF export'):
        parse_recipe(monkeypatch, tmp_path, ['--eval.eval_at_end', *extra])


def test_final_eval_cli_preserves_existing_outputs(monkeypatch, tmp_path):
    output = tmp_path / 'existing-final'
    output.mkdir()
    with pytest.raises(ValueError, match='already exists'):
        parse_recipe(monkeypatch, tmp_path, ['--eval.dataset', 'verified', '--eval.eval_at_end',
                                            '--eval.final_output_dir', str(output)])


def test_checkpoint_recipe_requires_same_climb_semantics(monkeypatch, tmp_path):
    from molt.trainer.algorithm.frognano import recipe_state
    from molt.trainer.rl_trainer import BaseRLTrainer

    args = parse_recipe(monkeypatch, tmp_path)
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = args
    state = {"global_step": 2, "batches_consumed": 3, "frognano_recipe": recipe_state(args)}
    trainer.restore_frognano_state(state)
    assert trainer.batches_consumed == 3
    state["frognano_recipe"]["delta"] = 0.3
    with pytest.raises(ValueError, match="recipe differs"):
        trainer.restore_frognano_state(state)


def test_weights_only_requires_explicit_checkpoint_loading(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="load_weights_only"):
        parse_recipe(monkeypatch, tmp_path, ["--ckpt.load_weights_only"])


def test_async_profile_is_accepted(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, asynchronous=True)
    assert not args.train.force_sync_mode


def test_checkpoint_with_previous_recipe_requires_new_climb(monkeypatch, tmp_path):
    from molt.trainer.algorithm.frognano import recipe_state
    from molt.trainer.rl_trainer import BaseRLTrainer

    args = parse_recipe(monkeypatch, tmp_path)
    previous_recipe = recipe_state(args)
    previous_recipe["schema_version"] = 1
    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = args
    with pytest.raises(ValueError, match="recipe differs"):
        trainer.restore_frognano_state({"global_step": 1, "frognano_recipe": previous_recipe})


@pytest.mark.parametrize("force_sync", [False, True])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("queue_size", [1, 2])
def test_dppo_accepts_rollout_scheduling(monkeypatch, tmp_path, force_sync, partial, queue_size):
    extra = ["--train.async_queue_size", str(queue_size)]
    if partial:
        extra.append("--train.partial_rollout_enable")
    args = parse_recipe(monkeypatch, tmp_path, extra, asynchronous=not force_sync)
    assert args.train.force_sync_mode == force_sync
    assert args.train.partial_rollout_enable == partial
    assert args.train.async_queue_size == queue_size


def test_passk_cli_defaults_and_orthogonal_seeds(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path)
    assert args.eval.pass_k == 3 and args.eval.seeds == [42]
    args = parse_recipe(monkeypatch, tmp_path, ['--eval.pass_k', '5', '--eval.seeds', '42', '43'])
    assert args.eval.pass_k == 5 and args.eval.seeds == [42, 43]


@pytest.mark.parametrize('extra', [
    ['--eval.pass_k', '0'], ['--eval.pass_k', '-1'],
    ['--eval.pass_k', '2', '--eval.n_samples_per_prompt', '3'],
])
def test_passk_cli_rejects_invalid_counts(monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match='--eval.'):
        parse_recipe(monkeypatch, tmp_path, extra)


def test_explicit_avg_and_pass_cli(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, [
        '--eval.avg_k', '3', '--eval.pass_k', '1', '--eval.max_samples', '200',
        '--eval.avg_k', '5', '--eval.pass_k', '2'])
    assert args.eval.avg_k == 5 and args.eval.pass_k == 2
    assert args.eval.max_samples == 200

def test_explicit_pass_disabled_cli(monkeypatch, tmp_path):
    args = parse_recipe(monkeypatch, tmp_path, ['--eval.pass_k', '0', '--eval.avg_k', '3'])
    assert args.eval.pass_k is None and args.eval.avg_k == 3
