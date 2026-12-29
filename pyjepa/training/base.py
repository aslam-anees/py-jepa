"""Base trainer shared by I-JEPA / V-JEPA / LeWM training engines.

We deliberately avoid a giant Lightning-style abstraction. The trainer just:
- holds device/dtype/seed state,
- wires up the optimizer + schedulers + AMP scaler,
- runs a basic epoch loop,
- handles checkpoint save/load,
- exposes hooks (``on_step``, ``on_epoch_end``) so users can extend it.

Subclasses implement ``train_step(batch) -> dict``.
"""

from __future__ import annotations

import random
import numpy as np
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from ..device.backend import autocast_dtype_for, get_device, seed_all, to_device
from ..device.precision import autocast, get_grad_scaler
from ..utils.checkpoint import CheckpointManager
from ..utils.logging import MetricTracker, get_logger

logger = get_logger()


@dataclass
class TrainConfig:
    """All the knobs the base trainer needs.

    Anything model-specific (loss coefficients, mask configs) belongs in the
    subclass-specific config, not here.
    """

    output_dir: str = "runs/exp"
    device: str = "auto"
    seed: int = 0
    epochs: int = 100
    log_every: int = 20
    save_every_epochs: int = 1
    keep_last_ckpts: int = 3
    amp_dtype: str = "auto"  # "auto" | "bf16" | "fp16" | "fp32" | "none"
    grad_clip: Optional[float] = 1.0
    compile_model: bool = False
    deterministic: bool = False
    resume: bool = False
    schedule_epochs: Optional[int] = None
    monitor: Optional[str] = None
    mode: str = "min"
    accumulate_steps: int = 1
    debug: bool = False
    progress: bool = True


@dataclass
class TrainState:
    epoch: int = 0
    step: int = 0
    best_loss: float = float("inf")
    extra: dict = field(default_factory=dict)


class BaseTrainer:
    """Lightweight, hook-friendly training engine."""

    def __init__(self, model: nn.Module, config: TrainConfig) -> None:
        if config.epochs < 1 or config.save_every_epochs < 0 or config.keep_last_ckpts < 0:
            raise ValueError("Check epochs and checkpoint intervals")
        if config.accumulate_steps<1 or config.mode not in ("min","max"):
            raise ValueError("Use positive accumulate_steps and mode min or max")
        self.config = config
        self.device = get_device(config.device)
        seed_all(config.seed, deterministic=config.deterministic)

        self.model = model.to(self.device)
        if config.compile_model:
            try:
                self.model = torch.compile(self.model)
            except Exception as e:
                logger.warning(f"torch.compile failed, falling back to eager: {e}")

        self.scaler = get_grad_scaler(self.device, enabled=autocast_dtype_for(self.device,config.amp_dtype)==torch.float16)
        self.state = TrainState()
        self.best_metric = float("inf") if config.mode=="min" else -float("inf")
        self.generators={}
        self._first=self._last=True
        self._divisor=1
        self.ckpt = CheckpointManager(config.output_dir, keep_last=config.keep_last_ckpts)
        self.metrics = MetricTracker(
            csv_path=Path(config.output_dir) / "metrics.csv",
            log_every=config.log_every,
        )

        # Hook lists
        self._on_step: list[Callable[[BaseTrainer, dict], None]] = []
        self._on_epoch_end: list[Callable[[BaseTrainer], None]] = []

    # --- Hooks --------------------------------------------------------------

    def on_step(self, fn: Callable[["BaseTrainer", dict], None]) -> Callable:
        self._on_step.append(fn)
        return fn

    def on_epoch_end(self, fn: Callable[["BaseTrainer"], None]) -> Callable:
        self._on_epoch_end.append(fn)
        return fn

    # --- To be implemented by subclasses ------------------------------------

    def train_step(self, batch: Any) -> dict:
        raise NotImplementedError

    # --- Shared loop --------------------------------------------------------

    def fit(self, train_loader, val_loader=None) -> TrainState:
        """Train through the configured epoch count, closing logs even on failure."""
        try:
            return self._fit(train_loader, val_loader)
        finally:
            self.metrics.close()

    def _fit(self, train_loader, val_loader=None) -> TrainState:
        """Run the full training loop.

        Args:
            train_loader: training DataLoader.
            val_loader: optional validation DataLoader (runs after each epoch).

        Returns:
            Final :class:`TrainState` with step/epoch/loss counters.
        """
        for label,loader in (("train",train_loader),("val",val_loader)):
            for name,obj in (("loader",loader),("sampler",getattr(loader,"sampler",None))):
                generator=getattr(obj,"generator",None)
                if isinstance(generator,torch.Generator):
                    self.generators[label+name]=generator
        self._schedule(train_loader)
        if self.config.resume:
            if not self.ckpt.latest_path.exists():
                raise FileNotFoundError(f"No checkpoint to resume in {self.config.output_dir}")
            self._maybe_resume()
        elif not self.state.step and any((self.ckpt.root/name).exists() for name in ("ckpt-latest.pt","metrics.csv","metrics.jsonl")):
            raise FileExistsError(f"Existing run in {self.ckpt.root}. Choose a fresh output_dir or set resume=True.")

        total_params = sum(p.numel() for p in self.model.parameters())
        model_name = _unwrap(self.model).__class__.__name__
        logger.info(
            f"starting training: model={model_name} "
            f"params={total_params:,} device={self.device} "
            f"epochs={self.config.epochs} amp={self.config.amp_dtype}"
        )

        self._fit_start_time = time.time()

        start_step = self.state.step
        start_epoch = self.state.epoch
        if start_epoch >= self.config.epochs:
            logger.info("Requested epochs already completed")
            return self.state
        for epoch in range(start_epoch, self.config.epochs):
            self.state.epoch = epoch
            self.metrics.meters.clear()
            self._train_epoch(train_loader)
            if val_loader is not None:
                self._validate(val_loader)
            summary = self.metrics.summary()
            self.state.extra.setdefault("history", []).append(summary)
            loss = summary.get("val/loss", summary.get("loss"))
            if loss is not None:
                self.state.best_loss = min(loss, self.state.best_loss)
            key=self.config.monitor or ("val/loss" if "val/loss" in summary else "loss")
            if self.config.monitor and key not in summary:
                raise ValueError(f"Missing monitored metric {key}")
            value=summary.get(key)
            improved=value is not None and (value<self.best_metric if self.config.mode=="min" else value>self.best_metric)
            if improved: self.best_metric=value
            for fn in self._on_epoch_end: fn(self)
            self.state.epoch = epoch + 1
            if self.config.save_every_epochs:
                if improved:
                    from ..utils.checkpoint import save_checkpoint
                    save_checkpoint(self.ckpt.root/"ckpt-best.pt",self.state_dict())
                if self.state.epoch % self.config.save_every_epochs==0 or self.state.epoch==self.config.epochs:
                    self.save_checkpoint()

        # Print end-of-training summary
        elapsed = time.time() - self._fit_start_time
        final_metrics = {k: m.avg for k, m in self.metrics.meters.items()}
        try:
            from ..utils.formatting import format_train_summary

            summary = format_train_summary(
                model_name=model_name,
                total_params=total_params,
                device=str(self.device),
                epochs=self.config.epochs - start_epoch,
                total_steps=self.state.step - start_step,
                elapsed=elapsed,
                final_metrics=final_metrics,
                output_dir=self.config.output_dir,
            )
            print(summary)
        except Exception:
            logger.info(f"training complete: {self.state.step} steps in {elapsed:.1f}s")

        return self.state

    def _schedule(self,loader):
        if not hasattr(self,"iterations_per_epoch"): return
        count=self.iterations_per_epoch
        if not count:
            try: count=len(loader)
            except TypeError as exc: raise ValueError("Set iterations_per_epoch for an unsized loader") from exc
        if count<1: raise ValueError("No training batches. Check batch_size and drop_last")
        steps=math.ceil(count/self.config.accumulate_steps)
        options=next(getattr(self,k) for k in ("ijepa_config","lewm_config","ft_config") if hasattr(self,k))
        epochs=self.config.schedule_epochs or self.config.epochs
        if epochs<self.config.epochs: raise ValueError("schedule_epochs must cover epochs")
        total=max(1,int(steps*epochs*getattr(options,"ipe_scale",1)))
        warmup=min(int(options.warmup_epochs*steps),total//10)
        self.scheduler.warmup_steps=max(1,warmup)
        self.scheduler.T_max=max(1,total-self.scheduler.warmup_steps)
        if hasattr(self,"ema"):
            self.wd_scheduler.T_max=total
            self.ema.schedule.total=total
        logger.info(f"Schedule • {total} optimizer steps • {warmup} warmup • peak LR {options.lr:g}")

    def _train_epoch(self, loader) -> None:
        self.model.train()
        t0 = time.time()
        live = self.config.progress and sys.stderr.isatty()
        label = f"Epoch {self.state.epoch + 1}/{self.config.epochs}"
        start = self.state.step
        with tqdm(loader, desc=label, dynamic_ncols=True, disable=not live, colour="cyan") as bar:
            for batch in bar:
                batch = to_device(batch, self.device)
                with torch.autograd.detect_anomaly() if self.config.debug else nullcontext():
                    metrics = self.train_step(batch)
                self.state.step += 1
                values = {
                    k: float(v)
                    for k, v in metrics.items()
                    if torch.is_tensor(v) or isinstance(v, (int, float))
                }
                self.metrics.step(**values)
                if live:
                    bar.set_postfix(
                        {k: f"{v:.4g}" for k, v in values.items() if k in ("loss", "lr", "grad_norm")},
                        refresh=False,
                    )
                for fn in self._on_step:
                    fn(self, metrics)
        if self.state.step == start:
            raise ValueError("No training batches. Check dataset size, batch_size and drop_last.")

        # Epoch summary line
        elapsed = time.time() - t0
        loss_avg = self.metrics.meters.get("loss")
        loss_str = f"{loss_avg.avg:.4f}" if loss_avg and loss_avg.count > 0 else "n/a"
        logger.info(f"epoch {self.state.epoch + 1}/{self.config.epochs} | {elapsed:.1f}s | loss={loss_str}")

    def _validate(self, loader) -> None:
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = to_device(batch, self.device)
                try:
                    metrics = self.val_step(batch)
                except NotImplementedError:
                    return
                if metrics:
                    values={k:float(v) for k,v in metrics.items()}
                    self.metrics.update(**{f"val/{k}":v for k,v in values.items()})
                    if self.metrics._csv_path is not None: self.metrics._csv_append(values,split="val")

    def val_step(self, batch: Any) -> dict:
        raise NotImplementedError

    # --- Helpers ------------------------------------------------------------

    @property
    def autocast(self):
        return autocast(self.device, dtype=self.config.amp_dtype)

    def backward_step(self, loss):
        """Catch invalid losses before updating any parameters."""
        if not torch.isfinite(loss.detach()).item():
            raise FloatingPointError(
                f"Non-finite loss at step {self.state.step + 1}. Check inputs or enable debug."
            )
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        norm = self.clip_grads(self.model.parameters())
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return norm

    def clip_grads(self, params) -> Optional[float]:
        if self.config.grad_clip is None or self.config.grad_clip <= 0:
            if not self.config.debug:
                return None
        limit = self.config.grad_clip or float("inf")
        return float(
            torch.nn.utils.clip_grad_norm_(
                list(params),
                limit if limit > 0 else float("inf"),
                error_if_nonfinite=self.config.debug or not self.scaler.is_enabled(),
            )
        )

    def save_checkpoint(self, extra: Optional[dict] = None) -> Path:
        state = self.state_dict()
        if extra:
            state.update(extra)
        path = self.ckpt.save(state, step=self.state.step)
        logger.info(f"saved checkpoint → {path}")
        return path

    def _components(self):
        for key in ("optimizer", "scheduler", "wd_scheduler", "scaler"):
            obj = getattr(self, key, None)
            if hasattr(obj, "state_dict"):
                yield key, obj
        schedule = getattr(getattr(self, "ema", None), "schedule", None)
        if hasattr(schedule, "state_dict"):
            yield "momentum", schedule

    def state_dict(self) -> dict:
        return {
            "model": _unwrap(self.model).state_dict(),
            "epoch": self.state.epoch,
            "completed_epochs": self.state.epoch,
            "step": self.state.step,
            "best_loss": self.state.best_loss,
            "history": self.state.extra.get("history", []),
            "config": {**vars(self.config), "output_dir": str(self.config.output_dir)},
            "best_metric": self.best_metric,
            "rng": torch.get_rng_state(),
            "random":random.getstate(),
            "numpy":_numpy_state(),
            "cuda_rng":torch.cuda.get_rng_state_all() if self.device.type=="cuda" else [],
            "generators":{k:g.get_state() for k,g in self.generators.items()},
            **{key: obj.state_dict() for key, obj in self._components()},
        }

    def _maybe_resume(self) -> None:
        sd = self.ckpt.latest()
        if sd is None:
            return
        _unwrap(self.model).load_state_dict(sd["model"])
        # Older end-of-epoch snapshots stored the zero-based epoch index.
        self.state.epoch = sd.get("completed_epochs", sd.get("epoch", -1) + 1)
        self.state.step = self.metrics.global_step = sd.get("step", 0)
        self.state.best_loss = sd.get("best_loss", float("inf"))
        self.state.extra["history"] = sd.get("history", [])
        for key, obj in self._components():
            if key in sd and sd[key]:
                obj.load_state_dict(sd[key])
            elif key in ("scheduler", "wd_scheduler", "momentum"):
                obj.load_state_dict({"step": self.state.step})
        if "rng" in sd:
            torch.set_rng_state(sd["rng"])
        self.best_metric=sd.get("best_metric",self.best_metric)
        if "random" in sd: random.setstate(sd["random"])
        if "numpy" in sd: np.random.set_state(sd["numpy"])
        if self.device.type=="cuda" and sd.get("cuda_rng"): torch.cuda.set_rng_state_all(sd["cuda_rng"])
        for key,g in self.generators.items():
            if key in sd.get("generators",{}): g.set_state(sd["generators"][key])
        logger.info(f"Resumed after {self.state.epoch} epochs, step {self.state.step}")


def _unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP / torch.compile wrappers."""
    for attr in ("_orig_mod", "module"):
        if hasattr(model, attr):
            model = getattr(model, attr)
    return model

def _numpy_state():
    name,keys,*rest=np.random.get_state()
    return (name,keys.tolist(),*rest)
