"""Real CPU collectives must pair metric names, independent of dictionary order."""
from datetime import timedelta
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _metric_worker(rank, directory):
    from molt.trainer.fsdp.strategy import FsdpStrategy

    # Exercise the production reduction without constructing a GPU trainer.
    torch.cuda.current_device = lambda: 'cpu'
    strategy = object.__new__(FsdpStrategy)
    dist.init_process_group('gloo', rank=rank, world_size=2,
                            init_method='file://' + directory + '/rendezvous',
                            timeout=timedelta(seconds=60))
    try:
        values = {'left': 1., 'right': 3.} if rank == 0 else {'right': 7., 'left': 5.}
        counts = {'left': 1., 'right': 0.} if rank == 0 else {'right': 1., 'left': 1.}
        nested = ({'values': values, 'counts': counts} if rank == 0 else
                  {'counts': counts, 'values': values})
        result = {op: strategy.all_reduce(nested, op) for op in ('mean', 'sum', 'max')}
        Path(directory, f'rank{rank}.json').write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def test_metric_names_survive_different_rank_dictionary_orders(tmp_path):
    mp.spawn(_metric_worker, args=(str(tmp_path),), nprocs=2, join=True)
    expected = {
        'mean': {'values': {'left': 3., 'right': 5.}, 'counts': {'left': 1., 'right': .5}},
        'sum': {'values': {'left': 6., 'right': 10.}, 'counts': {'left': 2., 'right': 1.}},
        'max': {'values': {'left': 5., 'right': 7.}, 'counts': {'left': 1., 'right': 1.}},
    }
    for rank in range(2):
        assert json.loads((tmp_path / f'rank{rank}.json').read_text()) == expected
