"""Small, model-independent helpers for explicitly configured evaluations."""
import hashlib
import json
import statistics


def derive_seed(seed, *parts):
    payload = json.dumps([seed, *parts], sort_keys=True, ensure_ascii=False, default=str)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], 'big')


def validate_eval_config(args):
    config = args.eval
    for name in ('max_len', 'max_turns'):
        value = getattr(config, name, None)
        if value is not None and value <= 0:
            raise ValueError(f'--eval.{name} must be positive')
    if type(getattr(config, 'pass_k', None)) is int and config.pass_k == 0:
        if getattr(config, 'avg_k', None) is None:
            raise ValueError('--eval.pass_k 0 requires --eval.avg_k')
        config.pass_k = None
    for name in ('pass_k', 'avg_k'):
        value = getattr(config, name, None)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f'--eval.{name} must be a positive integer')
    k = eval_attempt_count(config)
    if k is not None:
        count = getattr(config, 'n_samples_per_prompt', None)
        if count is not None and count != k:
            raise ValueError('--eval.n_samples_per_prompt must equal max(--eval.pass_k, --eval.avg_k); seeds are independent')
    seeds = getattr(config, 'seeds', None)
    if seeds is not None:
        if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
            raise ValueError('--eval.seeds requires distinct integers in [0, 2**32)')
        count = config.n_samples_per_prompt
        if count is None:
            count = args.rollout.n_samples_per_prompt
        if k is None and count not in (1, len(seeds)):
            raise ValueError('--eval.n_samples_per_prompt must be 1 (serial seeds) or len(eval.seeds) (parallel seeds)')


def eval_attempt_count(config):
    """Metrics share the same ordered attempts, independently within each seed."""
    counts = [getattr(config, name, None) for name in ('pass_k', 'avg_k')]
    return max((k for k in counts if k is not None), default=None)


def engine_context_length(args):
    if getattr(args.eval, 'execution', 'sync') == 'async':
        # Training rollout no longer serves eval's larger context budget. The
        # dedicated worker runs in sync/eval-only mode with its own engines.
        return args.data.max_len
    return max(args.data.max_len, getattr(args.eval, 'max_len', None) or args.data.max_len)


def aggregate_seed_metrics(results):
    """Equal-weight seed means; counts are per-seed means, never pooled denominators."""
    common = set.intersection(*(set(row['metrics']) for row in results))
    metrics = {}
    for key in sorted(common):
        values = [row['metrics'][key] for row in results]
        metrics[key] = statistics.mean(values)
        metrics[key + '_std'] = statistics.pstdev(values)
    for row in results:
        for key, value in row['metrics'].items():
            metrics[f"eval_seed_{row['seed']}_{key.removeprefix('eval_')}"] = value
    metrics['eval_num_seeds'] = float(len(results))
    return metrics
