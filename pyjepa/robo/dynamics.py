"""Action supervision for batches of single-episode latent sequences."""

import torch
from torch import nn


class InverseDynamics(nn.Module):
    """Training-only head mapping adjacent embeddings to executed actions."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        if min(latent_dim, action_dim, hidden) < 1:
            raise ValueError("Dimensions must be positive")
        self.net = nn.Sequential(nn.Linear(2 * latent_dim, hidden), nn.GELU(), nn.Linear(hidden, action_dim))

    def forward(self, z):
        if z.ndim != 3 or z.size(0) == 0 or z.size(1) < 2 or z.size(2) * 2 != self.net[0].in_features:
            raise ValueError("Expected [batch, time >= 2, latent_dim]")
        return self.net(torch.cat((z[:, :-1], z[:, 1:]), dim=-1))

    def loss(self, z, actions):
        """Accept T-1 transitions or T commands with an unused final command."""
        pred = self(z)
        if actions.ndim == 3 and actions.size(1) == z.size(1):
            actions = actions[:, :-1]
        if actions.shape != pred.shape:
            raise ValueError("Expected [batch, time - 1, action_dim] executed actions")
        return nn.functional.mse_loss(pred.float(), actions.detach().float())
