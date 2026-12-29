"""Policy wrappers — combine a planner + a world model into a callable that picks
actions for a given observation."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn


@dataclass
class PlanConfig:
    """Common knobs shared by all sampling-based planners."""

    horizon: int = 8  # plan length (number of action steps)
    action_block: int = 1  # actions executed before re-planning
    num_samples: int = 256  # candidate sequences per iteration
    num_elites: int = 32  # top-K kept (CEM)
    num_iters: int = 4  # refinement iterations
    action_dim: int = 2
    action_min: float | Sequence[float] | torch.Tensor = -1.0
    action_max: float | Sequence[float] | torch.Tensor = 1.0
    temperature: float = 1.0  # MPPI softmin temperature
    init_mean: Optional[torch.Tensor] = None
    init_std: float = 1.0
    seed: int = 0
    keep_batch: bool = False
    timeout_ms: Optional[float] = None
    fallback_action: Any = 0.0
    max_variance: Optional[float] = None

    def bounds(self, device):
        lo, hi = [
            torch.as_tensor(v, device=device, dtype=torch.float32).expand(self.action_dim)
            for v in (self.action_min, self.action_max)
        ]
        if not (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all():
            raise ValueError("Expected finite, ordered action bounds")
        return lo, hi


class RandomPolicy:
    """Pure-noise baseline — useful for sanity checks and as a planner warm-start."""

    def __init__(self, config: PlanConfig) -> None:
        self.cfg = config
        self.gen = torch.Generator().manual_seed(config.seed)

    def __call__(self, info: dict) -> torch.Tensor:
        H, A = self.cfg.horizon, self.cfg.action_dim
        lo, hi = self.cfg.bounds("cpu")
        a = torch.rand(H, A, generator=self.gen) * (hi - lo) + lo
        return a


class WorldModelPolicy:
    """Plan with a learned world model. Calls ``solver`` to optimize a cost.

    Solver signature: ``solver(model, info, action_init=None) -> best_actions``.
    """

    def __init__(
        self,
        model: nn.Module,
        solver: Any,
        config: PlanConfig,
        process: Optional[dict[str, Callable]] = None,
        transform: Optional[dict[str, Callable]] = None,
        *,
        filter=None,
    ) -> None:
        self.model = model
        self.solver = solver
        self.cfg = config
        self.process = process or {}
        self.transform = transform or {}
        self.filter = filter
        if filter is not None and config.action_block != 1:
            raise ValueError("Filtered policies require one observation per action")
        self.reset()

    def _apply_transform(self, info: dict) -> dict:
        out = {}
        for k, v in info.items():
            if k in self.transform:
                out[k] = self.transform[k](v)
            else:
                out[k] = v
        return out

    def _apply_process(self, info: dict) -> dict:
        out = {}
        for k, v in info.items():
            if k in self.process:
                out[k] = self.process[k](v)
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def __call__(self, info: dict) -> torch.Tensor:
        info = self._apply_transform(info)
        info = self._apply_process(info)

        deadline = None if self.cfg.timeout_ms is None else monotonic() + self.cfg.timeout_ms / 1000
        self.fallback_reason = None
        frames = info.get("pixels")
        if self.filter is not None:
            self._observe(info)
            frames = None
        past = info.get("past_actions", info.get("action"))
        if (
            frames is not None
            and frames.ndim == (6 if getattr(self.model, "num_cameras", 1) > 1 else 5)
            and frames.size(1) > 1
        ):
            need = frames.size(1) - 1
            if past is None and self._history is not None and self._history.size(1) >= need:
                info["past_actions"] = self._history[:, -need:]
        init = self._last_actions
        options = {}
        ref = next((v for v in info.values() if torch.is_tensor(v)), torch.zeros(1))
        device = (
            next(self.model.parameters(), ref).device if isinstance(self.model, nn.Module) else ref.device
        )
        if getattr(self.solver, "accepts_generator", False):
            rng_device = device if device.type == "cuda" else torch.device("cpu")
            if self._rng is None or self._rng.device != rng_device:
                self._rng = torch.Generator(device=rng_device).manual_seed(self.cfg.seed)
            options["generator"] = self._rng
        lo, hi = self.cfg.bounds(device)
        fallback = (
            torch.as_tensor(self.cfg.fallback_action, device=device, dtype=lo.dtype)
            .expand_as(lo)
            .clamp(lo, hi)
        )
        if not fallback.isfinite().all():
            raise ValueError("Fallback must be finite")
        try:
            if deadline is not None:
                if monotonic() >= deadline:
                    raise TimeoutError
                if getattr(self.solver, "accepts_deadline", False):
                    options["deadline"] = deadline
            actions = self.solver(self.model, info, action_init=init, **options)
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError
        except TimeoutError:
            self.fallback_reason = "timeout"
            shape = (self.cfg.horizon, self.cfg.action_dim)
            if len(ref) > 1 or self.cfg.keep_batch:
                shape = (len(ref), *shape)
            actions = fallback.expand(shape)
        if self.model is not None or self.filter is not None:
            invalid = ~actions.isfinite().all(dim=(-1, -2), keepdim=True)
            actions = actions.clamp(lo, hi)
            if self.filter is not None and self.cfg.max_variance is not None:
                uncertain = self.filter.cov.diagonal(dim1=-2, dim2=-1).amax(-1) > self.cfg.max_variance
                uncertain = uncertain | ~torch.isfinite(self.filter.cov).all(dim=(-1, -2))
                if uncertain.any():
                    self.fallback_reason = "uncertainty"
                invalid = invalid | uncertain.reshape(invalid.shape)
            actions = torch.where(invalid, fallback, actions)
        # Cache last plan, shifted by one step (warm-start)
        n = min(self.cfg.action_block, actions.size(-2))
        tail = actions[..., -1:, :].expand_as(actions[..., :n, :])
        self._last_actions = torch.cat([actions[..., n:, :], tail], -2)
        executed = actions[..., :n, :]
        recorded = executed.reshape(-1, n, actions.size(-1))
        prev = past if past is not None else self._history
        if prev is not None:
            recorded = torch.cat((prev.to(recorded), recorded), 1)
        self._history = recorded[:, -getattr(self.model, "history_size", 3) :].clone()
        return executed

    def _observe(self, info):
        kf = self.filter
        if not hasattr(kf, "mean"):
            raise ValueError("Reset the filter with the initial state and covariance")
        if hasattr(self.model, "rollout_latent"):
            raise ValueError(
                "Filter physical state with StateCost. For image planning use LatentHistory.advance(observer=...) and pass context_emb and goal_emb."
            )
        if self._history is not None:
            kf.predict(self._history[:, -1])
        measurement = info.get("measurement")
        if measurement is not None:
            kf.update(measurement)
        info["state"] = kf.mean

    act = __call__

    def reset(self):
        """Forget the previous episode's warm start."""
        if getattr(self, "_history", None) is not None and hasattr(self.filter, "initial_mean"):
            self.filter.reset(self.filter.initial_mean, self.filter.initial)
        self._last_actions = None
        self._history = None
        self._rng = None
        self.fallback_reason = None
