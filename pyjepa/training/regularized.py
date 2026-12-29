"""Train models returning a dictionary of scalar losses."""

from __future__ import annotations

from ..optim.factory import build_optimizer
from .base import BaseTrainer


class ObjectiveTrainer(BaseTrainer):
    """Use a model-defined loss with AdamW or a user-supplied optimizer."""

    def __init__(self, model, config, *, lr=1e-3, weight_decay=0.04, optimizer=None):
        super().__init__(model, config)
        self.optimizer = optimizer or build_optimizer([model], lr=lr, weight_decay=weight_decay)

    def val_step(self, batch):
        if isinstance(batch, (list, tuple)) and len(batch) == 1:
            batch = batch[0]
        return getattr(self.model, "training_step", self.model)(batch)
