import os
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.nn as nn


def is_distributed() -> bool:
    """True if launched via torchrun (RANK/WORLD_SIZE/LOCAL_RANK env vars set)."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed():
    """Initialize the NCCL process group if launched via torchrun.
    Returns (rank, world_size, local_rank). Returns (0, 1, 0) if not
    running distributed (single-process fallback)."""
    if not is_distributed():
        return 0, 1, 0

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    # long timeout: with sharded data the ranks load their shards one after another (host memory)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=6))

    return rank, world_size, local_rank


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class DDPBatchLossWrapper(nn.Module):
    """Thin wrapper so an AUSSIE Model's `batch_loss(batch)` can be called
    through DistributedDataParallel's forward hooks (DDP only wraps
    `forward()`, but AUSSIE models expose `batch_loss()` as their entry
    point). `self.inner` is registered as a submodule so DDP sees and
    synchronizes its parameters -- no parameters are copied, only
    referenced, so updates via the original model's `.parameters()` /
    `.state_dict()` remain valid for saving/loading checkpoints."""

    def __init__(self, model):
        super().__init__()
        self.inner = model

    def forward(self, batch):
        return self.inner.batch_loss(batch)