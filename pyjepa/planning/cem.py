"""Cross-Entropy Method planner — refits a diagonal Gaussian to elite samples.

Why CEM? It's the planner used in PLDM / LeWM evaluation. Simple, effective for
short horizons, embarrassingly parallel.
"""

from __future__ import annotations

from dataclasses import dataclass

from .policy import PlanConfig
from .solver import solve


@dataclass
class CEMConfig(PlanConfig):
    return_mean: bool = False
    momentum: float = 0.0  # interpolate (1-m)*new + m*old between iters


class CEMPlanner:
    """CEM optimizer over flat action sequences ``(H, A)``.

    Optimizes:
        action_seq* = argmin_a  E[ model.get_cost(info, a) ]

    by repeatedly sampling from a Gaussian, scoring with the model, and
    refitting the Gaussian to the top-``K`` candidates.
    """

    def __init__(self, config: CEMConfig | PlanConfig | None = None) -> None:
        if config is None:
            config = CEMConfig()
        if not isinstance(config, CEMConfig):
            cfg = CEMConfig()
            cfg.__dict__.update(config.__dict__)
            config = cfg
        self.cfg = config

    accepts_generator = True
    accepts_deadline = True

    def __call__(self, model, info, action_init=None, *, generator=None, deadline=None):
        return solve(self.cfg, model, info, action_init, "cem", generator, deadline)
