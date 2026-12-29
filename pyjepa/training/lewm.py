"""Train LeWM with one-step dynamics over an autoregressive horizon."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from ..losses.sigreg import SIGReg
from ..models.lewm import LeWM
from ..optim.factory import build_optimizer
from ..optim.schedulers import WarmupCosineSchedule
from .base import BaseTrainer, TrainConfig


@dataclass
class LeWMConfig:
    lr: float = 1e-4
    start_lr: float = 1e-5
    final_lr: float = 1e-6
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    history_size: int = 3
    num_preds: int = 1
    sigreg_weight: float = 1.0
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
        self.iterations_per_epoch=iterations_per_epoch
        iterations_per_epoch=iterations_per_epoch or 1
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
            start_lr=lewm_config.start_lr,
            ref_lr=lewm_config.lr,
            final_lr=lewm_config.final_lr,
            T_max=total_steps,
        )
        self.sigreg = SIGReg(knots=lewm_config.sigreg_knots, num_proj=lewm_config.sigreg_num_proj).to(self.device)

    def train_step(self,batch):
        self.optimizer.zero_grad(set_to_none=True)
        lr=self.scheduler.step()
        with self.autocast:
            metrics=self.val_step(batch)
        norm=self.backward_step(metrics["loss"])
        return {**{k:v.detach() for k,v in metrics.items()},"lr":lr,"grad_norm":norm if norm is not None else 0.}

    def val_step(self,batch):
        return world_loss(self.model,batch,self.lewm_config,self.sigreg)


def prediction_errors(model,z,actions,history,steps):
    from ..models.lewm import unroll
    if z.size(1)!=history+steps:
        raise ValueError("Set trajectory window = history_size + num_preds")
    pred=unroll(model,z[:,:history],actions,history,steps)
    return (pred-z[:,history:]).square().mean(-1)


def world_loss(model,batch,cfg,regularizer):
    encoded=model.encode({**batch,"action":torch.nan_to_num(batch["action"])})
    z=encoded["emb"]
    pred=prediction_errors(model,z,encoded["act_emb"],cfg.history_size,cfg.num_preds).mean()
    sig=regularizer(z.transpose(0,1))
    return {"loss":pred+cfg.sigreg_weight*sig,"loss_pred":pred,"loss_sigreg":sig}


def train_lewm(
    model: LeWM,
    train_loader,
    *,
    epochs: int = 100,
    lr: float = 1e-4,
    sigreg_weight: float = 1.0,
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
