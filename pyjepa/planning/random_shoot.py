"""Random shooting — sample N trajectories, pick the best. Baseline / warm-start."""

from __future__ import annotations

from .policy import PlanConfig
from .solver import solve


class RandomShootingPlanner:
    """Single-shot random sampling. Cheap, useful as a CEM warm-start."""

    def __init__(self, config: PlanConfig | None = None) -> None:
        self.cfg = config or PlanConfig()

    accepts_generator = True
    accepts_deadline = True

    def __call__(self, model, info, action_init=None, *, generator=None, deadline=None):
        return solve(self.cfg, model, info, action_init, "random_shoot", generator, deadline)
