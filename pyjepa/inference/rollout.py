"""Latent rollout helpers for world models.

Two flavours:
- :func:`rollout_latent`: pure functional rollout given encoder + predictor + actions.
- :class:`Rollout`: stateful version that keeps a per-call history buffer (useful
  inside an interactive policy loop).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


@torch.no_grad()
def rollout_latent(
    model: nn.Module,
    initial: dict,
    actions: torch.Tensor,
    history_size: int = 3,
) -> torch.Tensor:
    """Run a latent rollout for ``actions``.

    Args:
        model: a LeWM-style model implementing ``.encode()`` and ``.predict()``.
        initial: dict with ``pixels`` of shape ``(B, T_ctx, C, H, W)``.
        actions: future actions if initial contains past_actions (B, T_ctx-1, A).
            Otherwise pass the legacy combined history and future (B, T_total, A).
        history_size: how many past frames the predictor conditions on.

    Returns ``(B, T_total + 1, D)`` predicted embeddings.
    """
    pixels = initial["pixels"]
    if initial.get("past_actions") is not None:
        past = initial["past_actions"]
        if past.shape[:2] != (len(pixels), pixels.size(1) - 1):
            raise ValueError("Expected one past action per observed transition")
        actions = torch.cat([past, actions], dim=1)
    if (
        pixels.ndim != (6 if getattr(model, "num_cameras", 1) > 1 else 5)
        or actions.ndim != 3
        or pixels.size(0) != actions.size(0)
        or not 1 <= pixels.size(1) <= actions.size(1)
        or history_size < 1
    ):
        raise ValueError("Expected (B,T,C,H,W) and (B,S,A) with 1 <= T <= S and positive history_size")
    context = pixels.size(1)
    emb = model.encode({k: initial[k] for k in ("pixels", "joints") if k in initial})["emb"]
    act_full = model.action_encoder(actions)
    from ..models.lewm import unroll

    future = unroll(model, emb, act_full, history_size, actions.size(1) - context + 1)
    return torch.cat([emb, future], 1)


class Rollout:
    """Stateful wrapper used inside a policy loop.

    Maintains a window of the last ``history_size`` embeddings/actions and steps
    one frame at a time as the agent acts.
    """

    def __init__(self, model: nn.Module, history_size: int = 3) -> None:
        self.model = model
        self.history_size = history_size
        self.emb_history: Optional[torch.Tensor] = None
        self.act_history: Optional[torch.Tensor] = None

    @torch.no_grad()
    def reset(self, info: dict) -> torch.Tensor:
        """Encode the initial observation window and return the embedding."""
        if "past_actions" in info:
            info = {**info, "action": info["past_actions"]}
        out = self.model.encode(info)
        self.emb_history = out["emb"]
        self.act_history = out.get("act_emb")
        return self.emb_history

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Predict the next-state embedding given one new action."""
        if self.emb_history is None:
            raise RuntimeError("call reset(info) before step()")
        act_emb = self.model.action_encoder(action.unsqueeze(1))
        self.act_history = (
            torch.cat([self.act_history, act_emb], dim=1) if self.act_history is not None else act_emb
        )

        length = min(self.history_size, self.emb_history.size(1), self.act_history.size(1))
        ctx_emb = self.emb_history[:, -length:]
        ctx_act = self.act_history[:, -length:]
        pred = self.model.predict(ctx_emb, ctx_act)[:, -1:]
        self.emb_history = torch.cat([self.emb_history, pred], dim=1)
        return pred.squeeze(1)
