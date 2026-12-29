"""Joint embedding models using SIGReg instead of a moving target network."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..losses import SIGReg
from .contract import JointModel


class _Regularized(JointModel):
    def __init__(self, sigreg_weight: float, num_proj: int):
        super().__init__()
        if not 0 < sigreg_weight < 1 or num_proj < 1:
            raise ValueError("Use 0 < sigreg_weight < 1 and num_proj >= 1")
        self.weight = sigreg_weight
        self.regularizer = SIGReg(num_proj=num_proj)

    def _objective(self, prediction, embeddings):
        if embeddings.size(1) < 2:
            raise ValueError("SIGReg needs at least two samples per batch")
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            reg = self.regularizer(embeddings.float())
        loss = (1 - self.weight) * prediction + self.weight * reg
        return {"loss": loss, "prediction": prediction, "sigreg": reg}


class LeJEPA(_Regularized):
    """Align projected image views around their centroid. Pass views as (B,V,C,H,W)."""

    def __init__(
        self,
        encoder: nn.Module,
        projection_dim: int = 128,
        sigreg_weight: float = 0.05,
        num_proj: int = 256,
        projector: nn.Module | None = None,
        projector_norm: str | None = "batch",
    ):
        super().__init__(sigreg_weight, num_proj)
        self.encoder = encoder
        if projector is None:
            dim = encoder.embed_dim
            if projector_norm not in ("batch", None):
                raise ValueError("projector_norm must be 'batch' or None")
            norm = [nn.BatchNorm1d(dim, track_running_stats=False)] if projector_norm else []
            projector = nn.Sequential(nn.Linear(dim, dim), *norm, nn.GELU(), nn.Linear(dim, projection_dim))
        self.projector = projector

    def embed(self, images):
        features = self.encoder(images)
        return features.mean(1) if features.ndim == 3 else features

    def forward(self, views):
        if views.ndim != 5 or views.size(1) < 2:
            raise ValueError("Pass at least two aligned views (B,V,C,H,W)")
        features = self.embed(views.flatten(0, 1))
        z = self.projector(features).float().reshape(*views.shape[:2], -1)
        alignment = (z - z.mean(1, keepdim=True)).square().mean()
        return self._objective(alignment, z.transpose(0, 1))


class _CausalEncoder(nn.GRU):
    def forward(self, x):
        return super().forward(x)[0]


class TemporalJEPA(_Regularized):
    """Predict future embeddings of multivariate sequences (batch, time, channels).

    The recurrent context sees only the prefix. Each target is embedded from
    its own observation, without access to context or neighboring targets.
    """

    def __init__(
        self,
        channels: int = 1,
        hidden_dim: int = 64,
        horizon: int = 1,
        sigreg_weight: float = 0.05,
        num_proj: int = 256,
    ):
        super().__init__(sigreg_weight, num_proj)
        if min(channels, hidden_dim, horizon) < 1:
            raise ValueError("channels, hidden_dim and horizon must be positive")
        self.horizon = horizon
        self.encoder = _CausalEncoder(channels, hidden_dim, batch_first=True)
        self.target = nn.Sequential(
            nn.Linear(channels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.predictor = nn.Linear(hidden_dim, hidden_dim * horizon)

    def forecast(self, context):
        """Return (B, horizon, hidden_dim) future latent predictions."""
        state = self.encoder(context)[:, -1]
        return self.predictor(state).reshape(len(context), self.horizon, -1)

    def forward(self, x):
        if x.ndim != 3 or x.size(1) <= self.horizon:
            raise ValueError("Expected (B,T,C) with T > horizon")
        pred = self.forecast(x[:, : -self.horizon])
        target = self.target(x[:, -self.horizon :])
        return self._objective(F.mse_loss(pred.float(), target.float()), target.transpose(0, 1))
