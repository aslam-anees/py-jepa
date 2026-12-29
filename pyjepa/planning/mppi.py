"""Model-Predictive Path Integral planner.

MPPI is a soft-min update rule that weights every sampled trajectory by
``exp(-cost / temperature)`` and takes the (weighted) mean. It's smoother than
CEM (no hard elite cutoff) and often works better for continuous control.
"""

from __future__ import annotations

from dataclasses import dataclass

from .policy import PlanConfig
from .solver import solve


@dataclass
class MPPIConfig(PlanConfig):
    noise_std: float = 1.0
    update_momentum: float = 0.5


class MPPIPlanner:
    """Simple MPPI — single iteration of softmin reweighting per call."""

    def __init__(self, config: MPPIConfig | PlanConfig | None = None) -> None:
        if config is None:
            config = MPPIConfig()
        if not isinstance(config, MPPIConfig):
            cfg = MPPIConfig()
            cfg.__dict__.update(config.__dict__)
            config = cfg
        self.cfg = config

    accepts_generator = True
    accepts_deadline = True

    def __call__(self, model, info, action_init=None, *, generator=None, deadline=None):
        return solve(self.cfg, model, info, action_init, "mppi", generator, deadline)
