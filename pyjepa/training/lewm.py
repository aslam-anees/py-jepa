"""Train LeWM with one-step dynamics over an autoregressive horizon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..losses.sigreg import SIGReg
from ..models.lewm import LeWM
from ..optim.factory import build_optimizer
from ..optim.schedulers import WarmupCosineSchedule
from .base import BaseTrainer, TrainConfig


@dataclass
class LeWMConfig:
    lr: float = 1e-4
    start_lr: Optional[float] = None
    final_lr: Optional[float] = None
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    history_size: int = 3
    num_preds: int = 1
    sigreg_weight: float = 0.09
    sigreg_knots: int = 17
    sigreg_num_proj: int = 1024


class LeWMTrainer(BaseTrainer):
    """Trainer for :class:`LeWM` world model."""

    def __init__(
        self,
        model: LeWM,
        train_config: TrainConfig,
        lewm_config: LeWMConfig,
        iterations_per_epoch: Optional[int] = None,
    ) -> None:
        super().__init__(model, train_config)
        self.iterations_per_epoch = iterations_per_epoch
        iterations_per_epoch = iterations_per_epoch or 1
        self.lewm_config = lewm_config
        total_steps = iterations_per_epoch * train_config.epochs

        self.optimizer = build_optimizer(
            [model],
            lr=lewm_config.lr,
            weight_decay=lewm_config.weight_decay,
            optimizer="adamw",
        )
        self.scheduler = WarmupCosineSchedule(
            self.optimizer,
            warmup_steps=lewm_config.warmup_epochs * iterations_per_epoch,
            start_lr=min(lewm_config.lr, lewm_config.start_lr)
            if lewm_config.start_lr is not None
            else 0.1 * lewm_config.lr,
            ref_lr=lewm_config.lr,
            final_lr=min(lewm_config.lr, lewm_config.final_lr)
            if lewm_config.final_lr is not None
            else 0.01 * lewm_config.lr,
            T_max=total_steps,
        )
        self._samples = []
        self._collect_stats = False
        self.sigreg = SIGReg(knots=lewm_config.sigreg_knots, num_proj=lewm_config.sigreg_num_proj).to(
            self.device
        )

    def training_metrics(self, batch):
        # Keep a bounded calibration sample without iterating a user loader twice.
        if self._bn() is not None and len(self._samples) < 20 and self._collect_stats:
            pixels = batch["pixels"]
            count = max(1, min(32, 8_000_000 // (pixels[0].numel() * pixels.element_size())))
            self._samples.append(
                {k: batch[k][:count].detach().clone() for k in ("pixels", "joints") if k in batch}
            )
        return self.val_step(batch)

    def _bn(self):
        return next((m for m in self.model.projector.modules() if isinstance(m, torch.nn.BatchNorm1d)), None)

    @torch.no_grad()
    def prepare_eval(self):
        if not self._samples:
            return
        bn = self._bn()
        momentum = bn.momentum
        self.model.eval()
        try:
            bn.reset_running_stats()
            bn.train()
            bn.momentum = None
            for sample in self._samples:
                self.model.encode({k: v.to(self.device) for k, v in sample.items()})
        finally:
            bn.momentum = momentum
            self.model.train()
            self._samples.clear()

    def val_step(self, batch):
        cfg = self.lewm_config
        if getattr(self, "infer_horizon", False):
            from dataclasses import replace

            cfg = replace(cfg, num_preds=batch["pixels"].size(1) - cfg.history_size)
        return world_loss(self.model, batch, cfg, self.sigreg)


def prediction_errors(model, z, actions, history, steps):
    from ..models.lewm import unroll

    if z.size(1) != history + steps:
        raise ValueError("Set trajectory window = history_size + num_preds (e.g. 3 + 4 = 7)")
    pred = unroll(model, z[:, :history], actions, history, steps, include_context=True)
    return (pred - z[:, 1:]).square().mean(-1)


def world_loss(model, batch, cfg, regularizer):
    encoded = model.encode({**batch, "action": torch.nan_to_num(batch["action"])})
    z = encoded["emb"]
    pred = prediction_errors(model, z, encoded["act_emb"], cfg.history_size, cfg.num_preds).mean()
    sig = regularizer(z.transpose(0, 1))
    return {"loss": pred + cfg.sigreg_weight * sig, "loss_pred": pred, "loss_sigreg": sig}


def train_lewm(
    model: LeWM,
    train_loader,
    *,
    epochs: int = 100,
    lr: float = 1e-4,
    sigreg_weight: float = 0.09,
    history_size: int = 3,
    output_dir: str = "runs/lewm",
    val_loader=None,
    device: str = "auto",
    amp_dtype: str = "auto",
    **extra,
):
    """One-call LeWM training. Returns final TrainState."""
    options = {key: extra.pop(key) for key in LeWMConfig.__dataclass_fields__ if key in extra}
    train_cfg = TrainConfig(output_dir=output_dir, device=device, epochs=epochs, amp_dtype=amp_dtype, **extra)
    lewm_cfg = LeWMConfig(lr=lr, sigreg_weight=sigreg_weight, history_size=history_size, **options)
    ipe = len(train_loader) if hasattr(train_loader, "__len__") else None
    trainer = LeWMTrainer(model, train_cfg, lewm_cfg, iterations_per_epoch=ipe)
    return trainer.fit(train_loader, val_loader)
