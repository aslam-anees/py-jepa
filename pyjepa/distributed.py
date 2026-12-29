"""Distributed training helpers — DDP, FSDP, and torchrun integration.

We keep the API minimal because PyTorch's own primitives are already good.
What's missing in PyTorch is sane defaults and a single call to set everything
up correctly. That's what this module provides.

Typical usage with ``torchrun``::

    # train.py
    import pyjepa
    pyjepa.distributed.init()
    model = pyjepa.distributed.wrap(model, strategy="ddp")

Then::

    torchrun --nproc-per-node=4 train.py
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

import logging

logger = logging.getLogger("pyjepa")


# ---------------------------------------------------------------------------
# Environment + init
# ---------------------------------------------------------------------------


def is_dist_available() -> bool:
    """True if torch.distributed is built into this wheel."""
    return dist.is_available()


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if is_initialized() else 0


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return rank() == 0


def init(backend: Optional[str] = None) -> None:
    """Initialize the process group using torchrun's env-vars.

    Auto-selects ``nccl`` for CUDA and ``gloo`` for CPU/MPS.
    """
    if not is_dist_available():
        logger.info("torch.distributed not available; running single-process.")
        return
    if is_initialized():
        return

    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    if "RANK" not in os.environ:
        logger.info("RANK env not set; skipping distributed init (single GPU mode).")
        return

    dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank())
    logger.info(
        f"distributed initialized: rank={rank()}/{world_size()} local_rank={local_rank()} backend={backend}"
    )


def shutdown() -> None:
    if is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Wrap model
# ---------------------------------------------------------------------------


def wrap(
    model: nn.Module,
    strategy: str = "ddp",
    find_unused_parameters: bool = False,
    **kwargs,
) -> nn.Module:
    """Wrap a model for distributed training.

    Args:
        model: an unwrapped ``nn.Module``.
        strategy: ``"ddp"`` (default) or ``"fsdp"``.
        find_unused_parameters: pass-through to DDP.
    """
    if not is_initialized():
        return model

    if strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        device_ids = [local_rank()] if torch.cuda.is_available() else None
        return DDP(
            model,
            device_ids=device_ids,
            find_unused_parameters=find_unused_parameters,
            **kwargs,
        )

    if strategy == "fsdp":
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        except ImportError as e:
            raise ImportError("FSDP not available in this torch build.") from e
        return FSDP(model, **kwargs)

    raise ValueError(f"Unknown strategy: {strategy!r}. Use 'ddp' or 'fsdp'.")


def all_reduce_mean(value: float) -> float:
    """Average a scalar across ranks (for logging)."""
    if not is_initialized():
        return value
    t = torch.tensor(value, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / world_size())


def barrier() -> None:
    if is_initialized():
        dist.barrier()


def init_distributed(backend=None):
    """Initialize under torchrun and return world size and rank."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        init(backend)
    return world_size(), rank()


class AllReduce(torch.autograd.Function):
    """SUM-then-AVERAGE all-reduce that is a no-op outside distributed."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if not is_initialized():
            return x
        x = x.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x.div_(world_size())
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad
