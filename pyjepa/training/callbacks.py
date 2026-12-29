"""Optional lifecycle hooks and portable run records."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from .._version import __version__


class Callback:
    def on_fit_start(self, trainer):
        pass

    def on_step_end(self, trainer, metrics):
        pass

    def on_validation_end(self, trainer, metrics):
        pass

    def on_epoch_end(self, trainer, metrics):
        pass

    def on_fit_end(self, trainer):
        pass


class EarlyStopping(Callback):
    """Stop after patience epochs without a sufficient improvement."""

    def __init__(self, monitor="val/loss", patience=5, min_delta=0.0, mode="min"):
        if patience < 1 or mode not in ("min", "max"):
            raise ValueError("Invalid patience or mode")
        self.monitor, self.patience, self.delta = monitor, patience, min_delta
        self.sign = 1 if mode == "min" else -1

    def on_fit_start(self, trainer):
        self.best, self.stale = float("inf"), 0
        for row in trainer.state.extra.get("history", []):
            self._update(row)

    def _update(self, metrics):
        if self.monitor not in metrics:
            raise ValueError(f"EarlyStopping needs {self.monitor}")
        score = self.sign * metrics[self.monitor]
        if score < self.best - self.delta:
            self.best, self.stale = score, 0
        else:
            self.stale += 1

    def on_epoch_end(self, trainer, metrics):
        self._update(metrics)
        if self.stale >= self.patience:
            trainer.stop_training = True


class Checkpoint(Callback):
    """Configure best/last checkpoints. The engine performs rank-zero writes."""

    def __init__(self, monitor=None, mode=None, every=None):
        if mode not in (None, "min", "max") or (every is not None and every < 1):
            raise ValueError("Invalid checkpoint mode or interval")
        self.monitor, self.mode, self.every = monitor, mode, every

    def configure(self, trainer):
        if self.monitor is not None:
            trainer.config.monitor = self.monitor
        if self.mode is not None:
            trainer.config.mode = self.mode
        if self.every is not None:
            trainer.config.save_every_epochs = self.every
        trainer.best_metric = float("inf") if trainer.config.mode == "min" else -float("inf")


def link_checkpoint(source: Path, name: str):
    """Keep legacy names without duplicating checkpoint storage where possible."""
    dest = source.parent / "checkpoints" / name
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    tmp.replace(dest)


class RunLogger(Callback):
    """Write portable records to the run directory, without an external service."""

    def on_fit_start(self, trainer):
        if not trainer.primary:
            return
        path = trainer.ckpt.root
        (path / "artifacts").mkdir(exist_ok=True)
        (path / "checkpoints").mkdir(exist_ok=True)
        config = {**asdict(trainer.config), "output_dir": str(path)}
        model = getattr(trainer.model, "_pyjepa_config", {})
        objective = next(
            (
                asdict(getattr(trainer, k))
                for k in ("ijepa_config", "ft_config", "lewm_config")
                if hasattr(trainer, k)
            ),
            {},
        )
        run = dict(
            model=model, training=config, objective=objective, data=getattr(trainer, "data_config", {})
        )
        # Custom factories may contain non-serializable objects. Never pickle them.
        run = json.loads(json.dumps(run, default=str))
        (path / "config.yaml").write_text(yaml.safe_dump(run), encoding="utf8")
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=2
            ).strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
        env = dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            pyjepa=__version__,
            device=str(trainer.device),
            cuda=torch.version.cuda,
            git=commit,
        )
        (path / "env.json").write_text(json.dumps(env, indent=2), encoding="utf8")
        self.path = path / "metrics.jsonl"
        self.path.touch()

    def record(self, trainer, split, metrics):
        if not trainer.primary:
            return
        with self.path.open("a", encoding="utf8") as f:
            for name, value in metrics.items():
                row = dict(
                    step=trainer.state.step,
                    epoch=trainer.state.epoch + 1,
                    split=split,
                    name=name,
                    value=value,
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")


class CollapseMonitor(Callback):
    """Sample encoder health without changing training modes or using labels."""

    def __init__(self, every=100, max_samples=64):
        if every < 1 or max_samples < 2:
            raise ValueError("Use every >= 1 and max_samples >= 2")
        self.every, self.max_samples = every, max_samples
        self.warned = False

    def before_clip(self, trainer):
        self.norms = {}
        if not trainer.primary or ((trainer.state.step + 1) % self.every and not trainer.last_batch):
            return
        modules = dict(trainer.model.named_children()) or {"model": trainer.model}
        for name, module in modules.items():
            norms = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
            if norms:
                self.norms["grad/" + name] = torch.stack(norms).norm()

    def check_initial(self, trainer):
        self.norms = {}
        self.rank_warned = False
        self.on_step_end(trainer, {})

    @torch.no_grad()
    def on_step_end(self, trainer, metrics):
        import warnings

        from ..diagnostics import embedding_stats
        from ..explain import evaluating
        from .ijepa import _extract_pixels

        if (trainer.state.step % self.every and not trainer.last_batch) or not trainer.primary:
            return
        model = trainer.model
        batch = trainer.batch
        if isinstance(batch, dict) and "pixels" in batch:
            batch = batch["pixels"]
        x = _extract_pixels(batch)[: self.max_samples]
        from ..models import LeJEPA, LeWM

        if isinstance(model, LeJEPA):
            x = x[:, 0]
        with evaluating(model):
            if isinstance(model, LeWM):
                inputs = {"pixels": x}
                if model.joint_dim:
                    inputs["joints"] = trainer.batch["joints"][: len(x)]
                z = model.encode(inputs)["emb"].flatten(0, 1)
            elif isinstance(model, LeJEPA):
                if len(x) < 2:
                    return
                z = model.projector(model.embed(x))
            else:
                encode = getattr(model, "encode", None) or model.encoder
                z = encode(x)
                if z.ndim == 3:
                    z = z.mean(1)
            report = embedding_stats(z, per_dimension=True, projected=isinstance(model, (LeWM, LeJEPA)))
            if hasattr(model, "target_encoder"):
                target = model.target_encoder(x).mean(1)
                report["target_distance"] = float((target - z).square().mean().sqrt())
        report.update({k: float(v) for k, v in self.norms.items() if torch.isfinite(v)})
        if report.get("low_rank") and not self.rank_warned:
            import warnings

            warnings.warn(
                "Low rank: features use under 10% of available dimensions.", RuntimeWarning, stacklevel=2
            )
            self.rank_warned = True
        if not report["finite"]:
            raise FloatingPointError("Non-finite encoder outputs")
        if "std" in report:
            values = report.pop("std")
            from statistics import median

            report.update({"std/min": min(values), "std/median": median(values), "std/max": max(values)})
        report.pop("output_shape")
        trainer.recorder.record(trainer, "health", report)
        if not trainer.state.step and report.get("collapsed"):
            warnings.warn(
                "Your images look very alike before training. Check input diversity.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif report.get("collapsed") and not self.warned:
            warnings.warn(
                "Possible embedding collapse. Check for duplicate inputs, reduce LR or increase regularization.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.warned = True
