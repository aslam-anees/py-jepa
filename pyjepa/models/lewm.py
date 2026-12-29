"""LeWorldModel (LeWM) — Stable End-to-End JEPA world model from pixels.

Implementation of the model described in Maes & Le Lidec et al. (2026)
"LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from
Pixels" (https://arxiv.org/abs/2603.19312, https://le-wm.github.io/).

Key idea: rather than an EMA target encoder + a wall of regularizers (DINO/IJEPA),
LeWM trains a single encoder end-to-end with just two losses:

    L = ||predict(emb_t, a_t) - emb_{t+1}||^2  +  λ * SIGReg(emb)

where ``SIGReg`` is the Sketched Isotropic Gaussian Regularizer (in
:mod:`pyjepa.losses.sigreg`) that pushes the latent distribution toward a
standard Gaussian — provably preventing collapse without an EMA or stop-gradient.

The result is a ~15M-param model trainable on a single GPU in a few hours that
matches or beats foundation-model world models on planning benchmarks (PushT,
Cube, TwoRooms, Reacher).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..nn.transformer import AdaLNBlock, Transformer
from .action_encoder import ActionEmbedder, MLPProjector  # noqa: F401 - legacy imports
from .contract import JointModel, StepOutput


def _detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


class ARPredictor(nn.Module):
    """Autoregressive predictor used by LeWM.

    Takes the last ``T`` context embeddings + corresponding action embeddings and
    predicts the next embedding via a causal Transformer conditioned on actions
    through AdaLN-zero blocks.
    """

    def __init__(
        self,
        *,
        num_frames: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: Optional[int] = None,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        cond_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim or input_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            block_class=AdaLNBlock,
            cond_dim=cond_dim,
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, T, D)``  ``c``: ``(B, T, A_emb)``."""
        T = x.size(1)
        P = self.pos_embedding.size(1)
        if T <= P:
            pos = self.pos_embedding[:, :T]
        else:
            # Interpolate positional embedding to handle longer sequences at inference
            pos = F.interpolate(
                self.pos_embedding.permute(0, 2, 1),  # (1, D, P)
                size=T,
                mode="linear",
                align_corners=False,
            ).permute(0, 2, 1)  # (1, T, D)
        x = x + pos
        x = self.dropout(x)
        return self.transformer(x, c)


class LeWM(JointModel):
    """Latent end-to-end world model.

    Composed of:
    - ``encoder``: any image encoder returning either ``[B, D]`` or an HF-style
      object with ``.last_hidden_state[:, 0]`` (cls token).
    - ``predictor``: AR predictor on latent embeddings (typically
      :class:`ARPredictor`).
    - ``action_encoder``: embeds actions to a per-step tensor.
    - ``projector`` / ``pred_proj``: optional MLP heads applied to
      encoder/predictor outputs.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        projector: Optional[nn.Module] = None,
        pred_proj: Optional[nn.Module] = None,
        history_size: int = 3,
        num_cameras: int = 1,
        joint_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.num_cameras, self.joint_dim = num_cameras, joint_dim
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.history_size = history_size

    def _encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode a flat batch of pixels into a per-frame embedding ``(N, D)``."""
        # Prefer the JEPA-style call signature if available
        try:
            out = self.encoder(pixels, interpolate_pos_encoding=True)
        except TypeError:
            out = self.encoder(pixels)
        # HuggingFace ViTModel returns BaseModelOutput with last_hidden_state
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        if isinstance(out, (list, tuple)):
            out = out[-1]
        # If [B, N, D] take the mean over patch dim, else assume [B, D] already
        if out.ndim == 3:
            return out.mean(dim=1)
        return out

    def training_step(self, batch):
        from ..losses import SIGReg
        from ..training.lewm import LeWMConfig, world_loss

        cfg = LeWMConfig(
            history_size=self.history_size, num_preds=batch["pixels"].size(1) - self.history_size
        )
        return StepOutput(world_loss(self, batch, cfg, SIGReg().to(batch["pixels"].device)))

    def encode(self, info: dict) -> dict:
        """Encode observations (and optionally actions) into embeddings.

        Inputs:
            info["pixels"]: ``(B, T, C, H, W)`` or ``(B, C, H, W)`` (single frame)
            info["action"]: optional ``(B, T, A)``
        Outputs (in-place):
            info["emb"]:    ``(B, T, D)``
            info["act_emb"]: ``(B, T, A_emb)`` if action present.
        """
        if torch.is_tensor(info):
            return self.encode({"pixels": info})["emb"]
        from ..data.transforms import pixel_float

        pixels = pixel_float(info["pixels"])
        # Auto-promote single-frame (B, C, H, W) to (B, 1, C, H, W) for goal encoding
        views = self.num_cameras
        ndim = 6 if views > 1 else 5
        if pixels.ndim == ndim - 1:
            pixels = pixels.unsqueeze(1)
        if pixels.ndim != ndim or (views > 1 and pixels.size(2) != views):
            raise ValueError(f"Expected {views} camera views per frame")
        b, t = pixels.shape[:2]
        pixels_emb = self._encode_pixels(pixels.reshape(-1, *pixels.shape[-3:])).reshape(b * t, -1)
        if self.joint_dim:
            joints = info.get("joints")
            if joints is not None and joints.ndim == 2:
                joints = joints[:, None]
            if joints is None or joints.shape != (b, t, self.joint_dim):
                raise ValueError(f"Expected joints with shape {(b, t, self.joint_dim)}")
            pixels_emb = torch.cat((pixels_emb, joints.to(pixels_emb).flatten(0, 1)), 1)
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next-state embeddings autoregressively conditional on actions.

        ``emb``: ``(B, T, D)``   ``act_emb``: ``(B, T, A_emb)``  →  ``(B, T, D)``.
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))

    @torch.no_grad()
    def encode_context(self, info):
        """Encode observations once. past_actions[:,i] moved frame i to i+1."""
        pixels = info["pixels"]
        tiled = pixels.ndim == (7 if getattr(self, "num_cameras", 1) > 1 else 6)

        def encode_frame(x, key):
            batch = {"pixels": x}
            if key in info:
                batch["joints"] = info[key][:, 0] if tiled else info[key]
            return self.encode(batch)["emb"]

        if tiled:
            pixels = pixels[:, 0]
        z = encode_frame(pixels, "joints")
        past = info.get("past_actions", info.get("action"))
        if past is None and z.size(1) > 1:
            import warnings

            warnings.warn(
                "Multiple frames without past_actions. Planning from the latest frame only.",
                UserWarning,
                stacklevel=2,
            )
        if past is not None and past.ndim == 4:
            past = past[:, 0]
        if past is not None and past.shape[:2] != (len(z), z.size(1) - 1):
            raise ValueError("past_actions must have shape (B, context_frames - 1, action_dim)")
        result = {"context_emb": z, "past_actions": past}
        if "goal" in info:
            goal = info["goal"]
            result["goal_emb"] = encode_frame(goal[:, 0] if tiled else goal, "goal_joints")
        return result

    def rollout_latent(self, context, actions, history_size=None):
        """Return context followed by H predictions. Candidate zero starts now."""
        z = context["context_emb"]
        B, S, H, A = actions.shape
        past = context.get("past_actions")
        if past is None:
            # Without recorded transitions only the current state is known.
            z = z[:, -1:]
        else:
            actions = torch.cat([past[:, None].expand(-1, S, -1, -1), actions], dim=2)
        states = z[:, None].expand(-1, S, -1, -1).flatten(0, 1)
        controls = self.action_encoder(actions.flatten(0, 1))
        future = unroll(self, states, controls, history_size or self.history_size, H)
        return torch.cat([states, future], 1).reshape(B, S, -1, z.size(-1))

    @torch.no_grad()
    def rollout(self, info, action_sequence, history_size=None):
        context = self.encode_context(info)
        return {**info, "predicted_emb": self.rollout_latent(context, action_sequence, history_size)}

    def criterion(self, info: dict) -> torch.Tensor:
        """Per-candidate planning cost: ``||last_pred - last_goal||^2``.

        Tolerates either ``(B, T, D)`` or ``(B, S, T, D)`` goal embeddings —
        any missing sample dim is broadcast from the predicted rollout.
        """
        pred_emb = info["predicted_emb"]  # (B, S, T_total, D)
        goal_emb = info["goal_emb"]
        # Make goal_emb broadcastable to pred_emb shape
        while goal_emb.ndim < pred_emb.ndim:
            goal_emb = goal_emb.unsqueeze(1)
        last_pred = pred_emb[..., -1:, :]
        last_goal = goal_emb[..., -1:, :].expand_as(last_pred).detach()
        cost = F.mse_loss(last_pred, last_goal, reduction="none").sum(dim=tuple(range(2, pred_emb.ndim)))
        return cost

    @torch.no_grad()
    def get_cost(self, info: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        """Score (B,S,H,A) candidates against the goal without mutating info."""
        if "context_emb" not in info:
            device = action_candidates.device
            info = self.encode_context(
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in info.items()}
            )
        return self.criterion({**info, "predicted_emb": self.rollout_latent(info, action_candidates)})


def unroll(model, states, controls, history, steps, *, include_context=False):
    """One control per transition. No teacher forcing after the last observation."""
    if steps < 1 or history < 1 or controls.size(1) < states.size(1) + steps - 1:
        raise ValueError("Need a positive horizon and one action per transition")
    start = states.size(1)
    predictions = []
    for end in range(start, start + steps):
        trajectory = model.predict(states[:, -history:], controls[:, max(0, end - history) : end])
        current = trajectory[:, -1:]
        predictions.append(trajectory if include_context and end == start else current)
        states = torch.cat([states[:, -history:], current], 1)
    return torch.cat(predictions, 1)
