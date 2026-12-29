"""Dispatch to the same engines used by the original trainers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset

from ..models import IJEPA, LeWM
from .base import TrainConfig
from .ijepa import IJEPAConfig, IJEPATrainer
from .lewm import LeWMConfig, LeWMTrainer
from .regularized import ObjectiveTrainer


class _Columns(Dataset):
    def __init__(self, columns):
        if not columns or len({len(x) for x in columns.values()}) != 1:
            raise ValueError("Provide columns with matching sample counts")
        self.columns = columns

    def __len__(self):
        return len(next(iter(self.columns.values())))

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.columns.items()}


class _Views:
    def __init__(self, size):
        from ..data import build_image_transform

        self.transform = build_image_transform(size, use_torchvision=False)

    def __call__(self, image):
        x = self.transform(image)
        return torch.stack([x, x.flip(-1)])


def dataset(run, data):
    if isinstance(data, dict):
        return _Columns(data)
    if not isinstance(data, (str, Path)):
        return data
    from ..data import ImageDataset, VideoDataset, build_image_transform, build_video_transform

    if not Path(data).is_dir():
        raise FileNotFoundError(data)
    size = run.config["img_size"]
    if run.kind == "vjepa":
        return VideoDataset(data, num_frames=run.config["num_frames"], transform=build_video_transform(size))
    if run.kind not in ("ijepa", "lejepa"):
        raise ValueError("Folders require an image or video JEPA")
    transform = _Views(size) if run.kind == "lejepa" else build_image_transform(size, use_torchvision=False)
    return ImageDataset(data, transform=transform)


def make_loader(run, data, batch_size, shuffle, collate_fn=None):
    from ..experiment import _MergedBatches

    if isinstance(data, DataLoader):
        return data
    if isinstance(data, torch.Tensor) and run.kind in ("ijepa", "vjepa", "temporal", "lejepa"):
        run._validate(data, batch_size, training=True)
    ds = dataset(run, data)
    if isinstance(ds, IterableDataset):
        return DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn)
    if not len(ds):
        raise ValueError("Dataset is empty")
    sampler = None
    if torch.distributed.is_initialized():
        sampler = DistributedSampler(ds, shuffle=shuffle)
    if run.kind in ("lejepa", "temporal"):
        count = len(ds) if sampler is None else len(sampler)
        if min(count, batch_size) < 2:
            raise ValueError("SIGReg needs at least two samples per batch")
        if count % batch_size == 1:
            if sampler is None:
                sampler = torch.utils.data.RandomSampler(ds) if shuffle else range(len(ds))
            return DataLoader(ds, batch_sampler=_MergedBatches(sampler, batch_size), collate_fn=collate_fn)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler, collate_fn=collate_fn
    )


class Trainer:
    """Unified entry point for JEPA experiments and plain PyTorch modules."""

    def __init__(
        self,
        model,
        config=None,
        *,
        callbacks=(),
        lr=1e-3,
        weight_decay=0.04,
        mask_ratio=0.6,
        optimizer=None,
        objective=None,
        **options,
    ):
        from ..experiment import Experiment

        if config is not None and options:
            raise TypeError("Use TrainConfig or keyword training options")
        self.config = config or TrainConfig(**options)
        self.run = model if isinstance(model, Experiment) else None
        self.model = model.model if self.run else model
        self.callbacks = list(callbacks)
        self.lr = lr
        self.weight_decay = weight_decay
        self.mask_ratio = mask_ratio
        self.optimizer = optimizer
        self.objective = objective
        self.engine = None

    def fit(
        self, train_loader, val_loader=None, *, batch_size=8, collate_fn=None, on_step=None, on_epoch_end=None
    ):
        source = str(train_loader) if isinstance(train_loader, (str, Path)) else None
        if self.run:
            if isinstance(train_loader, (Dataset, DataLoader, dict, str, Path, torch.Tensor)):
                train_loader = make_loader(self.run, train_loader, batch_size, True, collate_fn)
            if val_loader is not None and isinstance(
                val_loader, (Dataset, DataLoader, dict, str, Path, torch.Tensor)
            ):
                val_loader = make_loader(self.run, val_loader, batch_size, False, collate_fn)
        if self.optimizer is not None:
            self.lr = max(float(g["lr"]) for g in self.optimizer.param_groups)
            if self.objective is not None:
                from dataclasses import replace

                self.objective = replace(self.objective, lr=self.lr)
        params = dict(lr=self.lr, weight_decay=self.weight_decay)
        if isinstance(self.model, IJEPA):
            if not 0 < self.mask_ratio < 1:
                raise ValueError("Use 0 < mask_ratio < 1")
            engine = IJEPATrainer(self.model, self.config, self.objective or IJEPAConfig(**params))
            engine.mask_ratio = self.mask_ratio
        elif isinstance(self.model, LeWM):
            options = self.objective or LeWMConfig(history_size=self.model.history_size, **params)
            engine = LeWMTrainer(self.model, self.config, options)
            engine.infer_horizon = self.objective is None
        else:
            engine = ObjectiveTrainer(self.model, self.config, **params)
        if self.optimizer is not None:
            engine.optimizer = self.optimizer
            if hasattr(engine, "scheduler"):
                engine.scheduler.optimizer = self.optimizer
                engine.scheduler.scales = [
                    float(g["lr"]) / self.lr if self.lr else 0 for g in self.optimizer.param_groups
                ]
            if hasattr(engine, "wd_scheduler"):
                del engine.wd_scheduler
        self.engine = engine
        engine.callbacks = self.callbacks
        engine.data_config = dict(
            source=source,
            batch_size=getattr(train_loader, "batch_size", None),
            mask_ratio=self.mask_ratio,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        if on_step:
            engine.on_step(on_step)
        if on_epoch_end:
            engine.on_epoch_end(on_epoch_end)
        return engine.fit(train_loader, val_loader)
