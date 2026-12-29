"""Compatibility imports for distributed training."""

from ..distributed import (
    AllReduce,
    barrier,
    init_distributed,
    is_main_process,
    rank as get_rank,
    local_rank as get_local_rank,
    world_size as get_world_size,
    is_initialized as is_distributed,
)

__all__ = [
    "AllReduce",
    "barrier",
    "init_distributed",
    "is_main_process",
    "get_rank",
    "get_local_rank",
    "get_world_size",
    "is_distributed",
]
