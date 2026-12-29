"""Distributed training glue. Safe to call from non-distributed contexts."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist


def init_distributed(backend: Optional[str] = None) -> Tuple[int, int]:
    """Initialize ``torch.distributed`` if env vars indicate distributed launch.

    Returns ``(world_size, rank)``. When not distributed returns ``(1, 0)``.

    Picks ``nccl`` for CUDA, ``gloo`` for CPU/MPS/Windows. Honors RANK / LOCAL_RANK
    / WORLD_SIZE / MASTER_ADDR / MASTER_PORT.
    """
    from ..distributed import init

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        init(backend)
    return get_world_size(), get_rank()


def is_distributed():
    from ..distributed import is_initialized

    return is_initialized()


def get_world_size():
    from ..distributed import world_size

    return world_size()


def get_rank():
    from ..distributed import rank

    return rank()


def get_local_rank():
    from ..distributed import local_rank

    return local_rank()


def is_main_process():
    return get_rank() == 0


def barrier():
    from ..distributed import barrier as wait

    wait()


class AllReduce(torch.autograd.Function):
    """SUM-then-AVERAGE all-reduce that is a no-op outside distributed."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if not is_distributed():
            return x
        x = x.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x.div_(get_world_size())
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad
