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

import math
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from tqdm import tqdm

from ..device.backend import autocast_dtype_for, get_device, seed_all, to_device
from ..device.precision import autocast, get_grad_scaler
from ..utils.checkpoint import CheckpointManager
from ..utils.logging import MetricTracker, get_logger
from .callbacks import Checkpoint, RunLogger, link_checkpoint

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
        if config.accumulate_steps < 1 or config.mode not in ("min", "max"):
            raise ValueError("Use positive accumulate_steps and mode min or max")
        self.config = config
        self.distributed = dist.is_initialized() and dist.get_world_size() > 1
        self.primary = not self.distributed or dist.get_rank() == 0
        self.stop_training = False
        self.callbacks = []
        self.ddp = None
        self.device = get_device(config.device)
        seed_all(config.seed, deterministic=config.deterministic)

        self.model = model.to(self.device)
        if config.compile_model:
            try:
                self.model = torch.compile(self.model)
            except Exception as e:
                logger.warning(f"torch.compile failed, falling back to eager: {e}")

        self.scaler = get_grad_scaler(
            self.device, enabled=autocast_dtype_for(self.device, config.amp_dtype) == torch.float16
        )
        self.state = TrainState()
        self.best_metric = float("inf") if config.mode == "min" else -float("inf")
        self.generators = {}
        self._first = self._last = True
        self._divisor = 1
        self._last_momentum = 0.0
        self.ckpt = CheckpointManager(config.output_dir, keep_last=config.keep_last_ckpts)
        self.metrics = MetricTracker(
            csv_path=Path(config.output_dir) / "metrics.csv" if self.primary else None,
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

    def training_metrics(self, batch):
        return self.val_step(batch)

    def train_step(self, batch):
        """One microbatch. Schedules, optimizer and EMA advance once per update."""
        if self._first:
            self.optimizer.zero_grad(set_to_none=True)
            self._rates = {}
            for name, key in (("scheduler", "lr"), ("wd_scheduler", "wd")):
                if hasattr(self, name):
                    self._rates[key] = getattr(self, name).step()
        with self.autocast:
            metrics = self.ddp(batch) if self.ddp is not None else self.training_metrics(batch)
        norm = self.backward_step(metrics["loss"])
        result = {k: v.detach() if torch.is_tensor(v) else v for k, v in metrics.items()}
        result.update(self._rates)
        if self._last:
            result["grad_norm"] = norm if norm is not None else 0.0
            if hasattr(self, "ema"):
                result["ema"] = self.ema.update() if self._updated else self._last_momentum
                self._last_momentum = result["ema"]
        return result

    def _emit(self, hook, *args):
        for callback in self.callbacks:
            getattr(callback, hook)(self, *args)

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
        self.recorder = next((c for c in self.callbacks if isinstance(c, RunLogger)), None)
        if self.recorder is None:
            self.recorder = RunLogger()
            self.callbacks.insert(0, self.recorder)
        for callback in self.callbacks:
            if isinstance(callback, Checkpoint):
                callback.configure(self)
        if self.distributed:
            from torch.nn.parallel import DistributedDataParallel

            self.ddp = DistributedDataParallel(
                _Objective(self.model, self.training_metrics),
                device_ids=[self.device.index or torch.cuda.current_device()]
                if self.device.type == "cuda"
                else None,
                find_unused_parameters=True,
            )
        for label, loader in (("train", train_loader), ("val", val_loader)):
            if (
                self.distributed
                and isinstance(loader, torch.utils.data.DataLoader)
                and not isinstance(_sampler(loader), torch.utils.data.DistributedSampler)
            ):
                raise ValueError("Use DistributedSampler with distributed DataLoaders")
            for name, obj in (("loader", loader), ("sampler", getattr(loader, "sampler", None))):
                generator = getattr(obj, "generator", None)
                if isinstance(generator, torch.Generator):
                    self.generators[label + name] = generator
        self._schedule(train_loader)
        if self.distributed:
            # Check for existing runs before rank zero starts writing.
            dist.barrier()
        if self.config.resume:
            if not self.ckpt.latest_path.exists():
                raise FileNotFoundError(f"No checkpoint to resume in {self.config.output_dir}")
            self._maybe_resume()
        elif not self.state.step:
            path = self.ckpt.root
            if self.primary and any(
                (path / name).exists()
                for name in ("ckpt-latest.pt", "metrics.csv", "metrics.jsonl", "config.yaml")
            ):
                number = 2
                while True:
                    candidate = path.with_name(f"{path.name}-{number}")
                    try:
                        candidate.mkdir()
                        path = candidate
                        break
                    except FileExistsError:
                        number += 1
                logger.info("Existing run preserved. Writing to %s", path)
            if self.distributed:
                paths = [str(path)]
                dist.broadcast_object_list(paths, src=0)
                path = Path(paths[0])
            if path != self.ckpt.root:
                self.config.output_dir = str(path)
                self.ckpt = CheckpointManager(path, keep_last=self.config.keep_last_ckpts)
                if self.primary:
                    self.metrics._csv_path = path / "metrics.csv"
        self.state.extra["output_dir"] = str(self.ckpt.root)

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
        if self.distributed:
            dist.barrier()
        self._emit("on_fit_start")
        for epoch in range(start_epoch, self.config.epochs):
            for loader in (train_loader, val_loader):
                sampler = _sampler(loader)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
            self.state.epoch = epoch
            self.metrics.meters.clear()
            self._collect_stats = val_loader is not None or bool(self.config.save_every_epochs)
            self._train_epoch(train_loader)
            if self._collect_stats:
                self.prepare_eval()
            if val_loader is not None:
                self._validate(val_loader)
            summary = self.metrics.summary()
            if val_loader is not None:
                self._emit("on_validation_end", summary)
            self.state.extra.setdefault("history", []).append(summary)
            loss = summary.get("val/loss", summary.get("loss"))
            if loss is not None:
                self.state.best_loss = min(loss, self.state.best_loss)
            key = self.config.monitor or ("val/loss" if "val/loss" in summary else "loss")
            if self.config.monitor and key not in summary:
                raise ValueError(f"Missing monitored metric {key}")
            value = summary.get(key)
            improved = value is not None and (
                value < self.best_metric if self.config.mode == "min" else value > self.best_metric
            )
            if improved:
                self.best_metric = value
            self._emit("on_epoch_end", summary)
            for fn in self._on_epoch_end:
                fn(self)
            self.state.epoch = epoch + 1
            if self.distributed:
                stop = torch.tensor(int(self.stop_training), device=self.device)
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                self.stop_training = bool(stop)
            if self.primary and self.config.save_every_epochs:
                if improved:
                    from ..utils.checkpoint import save_checkpoint

                    save_checkpoint(self.ckpt.root / "ckpt-best.pt", self.state_dict())
                    link_checkpoint(self.ckpt.root / "ckpt-best.pt", "best.pt")
                if (
                    self.state.epoch % self.config.save_every_epochs == 0
                    or self.state.epoch == self.config.epochs
                    or self.stop_training
                ):
                    self.save_checkpoint()

            if self.stop_training:
                break
        self._emit("on_fit_end")
        if not self.primary:
            return self.state
        # Print end-of-training summary
        elapsed = time.time() - self._fit_start_time
        final_metrics = {k: m.avg for k, m in self.metrics.meters.items()}
        try:
            from ..utils.formatting import format_train_summary

            summary = format_train_summary(
                model_name=model_name,
                total_params=total_params,
                device=str(self.device),
                epochs=self.state.epoch - start_epoch,
                total_steps=self.state.step - start_step,
                elapsed=elapsed,
                final_metrics=final_metrics,
                output_dir=self.config.output_dir,
            )
            print(summary)
        except Exception:
            logger.info(f"training complete: {self.state.step} steps in {elapsed:.1f}s")

        return self.state

    def prepare_eval(self):
        """Refresh model statistics before validation and checkpointing."""

    def _schedule(self, loader):
        if not hasattr(self, "iterations_per_epoch"):
            return
        count = self.iterations_per_epoch
        if not count:
            try:
                count = len(loader)
            except TypeError as exc:
                raise ValueError("Set iterations_per_epoch for an unsized loader") from exc
        if count < 1:
            raise ValueError("No training batches. Check batch_size and drop_last")
        steps = math.ceil(count / self.config.accumulate_steps)
        options = next(
            getattr(self, k) for k in ("ijepa_config", "lewm_config", "ft_config") if hasattr(self, k)
        )
        epochs = self.config.schedule_epochs or self.config.epochs
        if epochs < self.config.epochs:
            raise ValueError("schedule_epochs must cover epochs")
        total = max(1, int(steps * epochs * getattr(options, "ipe_scale", 1)))
        warmup = min(int(options.warmup_epochs * steps), total // 10)
        self.scheduler.warmup_steps = max(1, warmup)
        self.scheduler.T_max = max(1, total - self.scheduler.warmup_steps)
        if hasattr(self, "ema"):
            if hasattr(self, "wd_scheduler"):
                self.wd_scheduler.T_max = total
            self.ema.schedule.total = total
        logger.info(f"Schedule | {total} optimizer steps | {warmup} warmup | peak LR {options.lr:g}")

    def _flush(self, rows, split):
        # Batch scalar transfer and distributed reduction at logging boundaries.
        keys = list(rows[0])
        packed = torch.stack(
            [
                torch.stack([torch.as_tensor(row.get(k, 0.0), device=self.device).float() for k in keys])
                for row in rows
            ]
        )
        if self.distributed:
            dist.all_reduce(packed)
            packed.div_(dist.get_world_size())
        for offset, row in enumerate(packed.cpu().tolist(), 1 - len(rows)):
            values = dict(zip(keys, row))
            if not all(math.isfinite(v) for v in row):
                raise FloatingPointError(f"Non-finite {split} metric at step {self.state.step}")
            if split == "train":
                self.metrics.global_step = self.state.step + offset - 1
                self.metrics.step(**values)
            else:
                self.metrics.update(**{"val/" + k: v for k, v in values.items()})
                if self.primary:
                    self.metrics._csv_append(values, split="val")
        rows.clear()
        return values

    def _train_epoch(self, loader):
        self.model.train()
        live = self.primary and self.config.progress and sys.stderr.isatty()
        label = f"Epoch {self.state.epoch + 1}/{self.config.epochs}"
        limit = self.config.accumulate_steps
        try:
            length = len(loader)
        except TypeError:
            if limit > 1:
                raise ValueError("Accumulation requires a sized loader") from None
            length = None
        rows = []
        start = self.state.step
        with tqdm(loader, desc=label, dynamic_ncols=True, disable=not live, colour="cyan") as bar:
            for index, batch in enumerate(bar):
                self._first = index % limit == 0
                if self._first:
                    self._divisor = min(limit, length - index) if length is not None else 1
                    sums = {}
                self.last_batch = index + 1 == length
                self._last = index % limit == self._divisor - 1
                self.batch = to_device(batch, self.device)
                if self.state.step == 0 and self._first:
                    for callback in self.callbacks:
                        if hasattr(callback, "check_initial"):
                            callback.check_initial(self)
                sync = self.ddp.no_sync() if self.ddp is not None and not self._last else nullcontext()
                with sync, torch.autograd.detect_anomaly() if self.config.debug else nullcontext():
                    metrics = self.train_step(self.batch)
                for key, value in metrics.items():
                    if isinstance(value, (float, int, torch.Tensor)):
                        sums[key] = sums.get(key, 0) + value / (
                            self._divisor if key not in ("ema", "grad_norm") else 1
                        )
                if not self._last:
                    continue
                self.state.step += 1
                self._emit("on_step_end", sums)
                for fn in self._on_step:
                    fn(self, sums)
                rows.append(sums)
                if len(rows) >= max(1, self.config.log_every) or index + 1 == length:
                    values = self._flush(rows, "train")
                    if index + 1 != length:
                        self.recorder.record(self, "train", values)
                    if live:
                        bar.set_postfix(
                            {k: f"{v:.4g}" for k, v in values.items() if k in ("loss", "lr", "grad_norm")},
                            refresh=False,
                        )
        if rows:
            self._flush(rows, "train")
        self.batch = None
        if self.state.step == start:
            raise ValueError("No training batches. Check dataset size and batch_size")
        summary = self.metrics.summary()
        self.recorder.record(self, "train", summary)
        if self.primary:
            logger.info(f"{label} | loss {summary.get('loss', float('nan')):.5g}")

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        rows = []
        for batch in loader:
            try:
                metrics = self.val_step(to_device(batch, self.device))
            except NotImplementedError:
                return
            if metrics:
                rows.append(metrics)
            if len(rows) >= max(1, self.config.log_every):
                self._flush(rows, "val")
        if rows:
            self._flush(rows, "val")
        result = {k[4:]: v for k, v in self.metrics.summary().items() if k.startswith("val/")}
        if not result:
            raise ValueError("No validation batches")
        self.recorder.record(self, "val", result)

    def val_step(self, batch: Any) -> dict:
        raise NotImplementedError

    # --- Helpers ------------------------------------------------------------

    @property
    def autocast(self):
        return autocast(self.device, dtype=self.config.amp_dtype)

    def backward_step(self, loss):
        """Catch invalid losses before updating any parameters."""
        # Keep immediate checks on CPU and in debug mode. On accelerators
        # _flush validates every loss in the packed logging interval.
        if self.device.type == "cpu" or self.config.debug:
            finite = torch.isfinite(loss.detach()).int()
            if self.distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite:
                raise FloatingPointError(
                    f"Non-finite loss at step {self.state.step + 1}. Check inputs or enable debug."
                )
        self.scaler.scale(loss / self._divisor).backward()
        if not self._last:
            return None
        scale = self.scaler.get_scale() if self.scaler.is_enabled() else None
        self.scaler.unscale_(self.optimizer)
        for cb in self.callbacks:
            if hasattr(cb, "before_clip"):
                cb.before_clip(self)
        norm = self.clip_grads(self.model.parameters())
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self._updated = scale is None or self.scaler.get_scale() >= scale
        if not self._updated:
            logger.warning("AMP overflow at step %d. Skipped optimizer update.", self.state.step + 1)
            return None
        return norm

    def clip_grads(self, params) -> Optional[float]:
        if self.config.grad_clip is None or self.config.grad_clip <= 0:
            if not self.config.debug:
                return None
        limit = self.config.grad_clip or float("inf")
        return torch.nn.utils.clip_grad_norm_(
            list(params),
            limit if limit > 0 else float("inf"),
            error_if_nonfinite=self.config.debug or not self.scaler.is_enabled(),
        )

    def save_checkpoint(self, extra: Optional[dict] = None) -> Path:
        if not self.primary:
            return self.ckpt.latest_path
        state = self.state_dict()
        if extra:
            state.update(extra)
        path = self.ckpt.save(state, step=self.state.step)
        link_checkpoint(self.ckpt.latest_path, "last.pt")
        logger.info(f"saved checkpoint -> {path}")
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
            "build": _build_options(_unwrap(self.model)),
            "epoch": self.state.epoch,
            "completed_epochs": self.state.epoch,
            "step": self.state.step,
            "best_loss": self.state.best_loss,
            "history": self.state.extra.get("history", []),
            "config": {**vars(self.config), "output_dir": str(self.config.output_dir)},
            "best_metric": self.best_metric,
            "format_version": 2,
            "rng": torch.get_rng_state(),
            "random": random.getstate(),
            "numpy": _numpy_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
            "generators": {k: g.get_state() for k, g in self.generators.items()},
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
                try:
                    obj.load_state_dict(sd[key])
                except ValueError:
                    if key != "optimizer" or "format_version" in sd:
                        raise
                    logger.warning(
                        "Legacy weight decay groups differ. Restored model but restarted optimizer."
                    )
            elif key in ("scheduler", "wd_scheduler", "momentum"):
                obj.load_state_dict({"step": self.state.step})
        if "rng" in sd:
            torch.set_rng_state(sd["rng"])
        self.best_metric = sd.get("best_metric", self.best_metric)
        if "random" in sd:
            random.setstate(sd["random"])
        if "numpy" in sd:
            np.random.set_state(sd["numpy"])
        if self.device.type == "cuda" and sd.get("cuda_rng"):
            torch.cuda.set_rng_state_all(sd["cuda_rng"])
        for key, g in self.generators.items():
            if key in sd.get("generators", {}):
                g.set_state(sd["generators"][key])
        logger.info(f"Resumed after {self.state.epoch} epochs, step {self.state.step}")


def _unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP / torch.compile wrappers."""
    for attr in ("_orig_mod", "module"):
        if hasattr(model, attr):
            model = getattr(model, attr)
    return model


def _numpy_state():
    name, keys, *rest = np.random.get_state()
    return (name, keys.tolist(), *rest)


def _sampler(loader):
    return getattr(getattr(loader, "batch_sampler", None), "sampler", getattr(loader, "sampler", None))


class _Objective(nn.Module):
    """Ensure DDP sees the full loss graph, including non-forward model methods."""

    def __init__(self, model, step):
        super().__init__()
        self.model = model
        self.step = step

    def forward(self, batch):
        return self.step(batch)


def _build_options(model):
    """Checkpoints must remain weights-only loadable for custom factories."""
    import json

    try:
        return json.loads(json.dumps(getattr(model, "_pyjepa_config", None)))
    except (TypeError, ValueError):
        return None
