"""Train models returning a dictionary of scalar losses."""

from __future__ import annotations

import torch

from .base import BaseTrainer


class ObjectiveTrainer(BaseTrainer):
    """Use a model-defined loss with AdamW or a user-supplied optimizer."""

    def __init__(self, model, config, *, lr=1e-3, weight_decay=0.04, optimizer=None):
        super().__init__(model, config)
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def train_step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast:
            metrics = self.model(batch)
        norm = self.backward_step(metrics["loss"])
        return {**{k: v.detach() for k, v in metrics.items()}, "grad_norm": norm or 0.0}

    def val_step(self, batch):
        return self.model(batch)
