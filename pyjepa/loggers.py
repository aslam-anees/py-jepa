"""Optional experiment-tracking integrations: WandB, Tensorboard, CSV, MLflow.

All loggers share the same minimal interface::

    log = WandBLogger(project="my-project")
    log.log({"loss": 0.1, "lr": 1e-4}, step=42)
    log.close()

They are designed to plug into :class:`pyjepa.BaseTrainer`'s ``on_step`` /
``on_epoch_end`` hooks without any other glue::

    trainer.on_step(lambda t, m: log.log(m, step=t.state.step))
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any, Optional


class _BaseLogger:
    """Common no-op base. Subclasses override."""
    def _warn(self,error):
        if not getattr(self,"_warned",False):
            warnings.warn(f"{type(self).__name__} failed: {error}",RuntimeWarning,stacklevel=3)
            self._warned=True

    def log(self, metrics: dict, step: Optional[int] = None) -> None: ...
    def log_hparams(self, params: dict) -> None: ...
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# CSV logger (zero dependencies)
# ---------------------------------------------------------------------------

class CSVLogger(_BaseLogger):
    """Append-only CSV of metrics. Always available."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: list[str] = []
        self._fh = None
        self._writer = None

    def _ensure_writer(self, sample: dict) -> None:
        if self._writer is not None:
            return
        self._keys = ["step"] + sorted(sample.keys())
        self._fh = open(self.path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self._keys)
        if self.path.stat().st_size == 0:
            self._writer.writeheader()

    def log(self, metrics: dict, step: Optional[int] = None) -> None:
        self._ensure_writer(metrics)
        row = {"step": step or 0}
        row.update({k: float(v) if isinstance(v, (int, float)) else v
                    for k, v in metrics.items() if k in self._keys})
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()


# ---------------------------------------------------------------------------
# WandB
# ---------------------------------------------------------------------------

class WandBLogger(_BaseLogger):
    """Weights & Biases integration. Requires ``pip install wandb``."""

    def __init__(
        self,
        project: str,
        run_name: Optional[str] = None,
        config: Optional[dict] = None,
        entity: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        try:
            import wandb  # noqa: F401
        except ImportError as e:
            raise ImportError("Install wandb: pip install wandb") from e
        import wandb
        self.wandb = wandb
        self.run = wandb.init(
            project=project,
            name=run_name,
            entity=entity,
            config=config or {},
            **kwargs,
        )

    def log(self, metrics: dict, step: Optional[int] = None) -> None:
        self.wandb.log(metrics, step=step)

    def log_hparams(self, params: dict) -> None:
        self.wandb.config.update(params, allow_val_change=True)

    def close(self) -> None:
        self.wandb.finish()


# ---------------------------------------------------------------------------
# Tensorboard
# ---------------------------------------------------------------------------

class TensorboardLogger(_BaseLogger):
    """TensorBoard integration. Requires ``pip install tensorboard``."""

    def __init__(self, log_dir: str | Path) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise ImportError(
                "Install tensorboard: pip install tensorboard"
            ) from e
        self.writer = SummaryWriter(str(log_dir))

    def log(self, metrics: dict, step: Optional[int] = None) -> None:
        for k, v in metrics.items():
            try:
                self.writer.add_scalar(k, float(v), step or 0)
            except Exception as exc:
                self._warn(exc)

    def log_hparams(self, params: dict) -> None:
        try:
            self.writer.add_hparams(params, {})
        except Exception as exc:
            self._warn(exc)

    def close(self) -> None:
        self.writer.close()


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------

class MLflowLogger(_BaseLogger):
    """MLflow integration. Requires ``pip install mlflow``."""

    def __init__(self, experiment: str, run_name: Optional[str] = None) -> None:
        try:
            import mlflow
        except ImportError as e:
            raise ImportError("Install mlflow: pip install mlflow") from e
        self.mlflow = mlflow
        mlflow.set_experiment(experiment)
        self.run = mlflow.start_run(run_name=run_name)

    def log(self, metrics: dict, step: Optional[int] = None) -> None:
        for k, v in metrics.items():
            try:
                self.mlflow.log_metric(k, float(v), step=step)
            except Exception as exc:
                self._warn(exc)

    def log_hparams(self, params: dict) -> None:
        for k, v in params.items():
            self.mlflow.log_param(k, v)

    def close(self) -> None:
        self.mlflow.end_run()


# ---------------------------------------------------------------------------
# Multi-logger fan-out
# ---------------------------------------------------------------------------

class MultiLogger(_BaseLogger):
    """Fan-out logger that forwards to several backends at once."""

    def __init__(self, *loggers: _BaseLogger) -> None:
        self.loggers = loggers

    def log(self, metrics: dict, step: Optional[int] = None) -> None:
        for lg in self.loggers:
            try:
                lg.log(metrics, step=step)
            except Exception as exc:
                self._warn(exc)

    def log_hparams(self, params: dict) -> None:
        for lg in self.loggers:
            try:
                lg.log_hparams(params)
            except Exception as exc:
                self._warn(exc)

    def close(self) -> None:
        for lg in self.loggers:
            try:
                lg.close()
            except Exception as exc:
                self._warn(exc)
