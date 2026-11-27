"""Sharded multi-GPU training: every rank must run the same number of training batches, or the
rank with one batch more waits in the gradient all-reduce until the NCCL timeout. Two CPU
processes (gloo) with training splits of different lengths end with the same length and the
same number of drop_last batches.

Run:  python -m pytest tests/test_distributed_shard.py -q
"""
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, random_split

from src.utils.distributed import truncate_to_common_length

BATCH = 16


def _worker(rank, world, n_events, port, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        data = torch.arange(n_events[rank])
        train, _ = random_split(data, [0.8, 0.2], generator=torch.Generator().manual_seed(1729))
        train = truncate_to_common_length(train, torch.device("cpu"))
        n_batches = len(DataLoader(train, batch_size=BATCH, drop_last=True))
        out[rank] = (len(train), n_batches, bool(torch.isin(train[:], data).all()))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("n_events", [(1000, 990), (500, 500), (321, 400)])
def test_ranks_get_the_same_number_of_batches(n_events):
    out = mp.Manager().dict()
    mp.spawn(_worker, args=(2, n_events, 29500 + sum(n_events) % 400, out), nprocs=2, join=True)
    own_train = [len(random_split(torch.arange(n), [0.8, 0.2])[0]) for n in n_events]
    lengths, batches, own = zip(*(out[r] for r in range(2)))
    assert lengths[0] == lengths[1] == min(own_train)
    assert batches[0] == batches[1]
    assert all(own), "each rank keeps only its own events"
