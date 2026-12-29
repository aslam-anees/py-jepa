"""Tensor-first experiments with access to the native model."""

from __future__ import annotations

from difflib import get_close_matches
from typing import Literal

import torch
from torch.utils.data import DataLoader

from .inference import Encoder
from .models import available_encoders, available_jepas, create_jepa
from .training import TrainConfig


def _check(value, choices):
    if value not in choices:
        match = get_close_matches(value, choices, n=1)
        hint = f" Did you mean {match[0]!r}?" if match else ""
        raise ValueError(f"Unknown option {value!r}.{hint} Choose from {', '.join(choices)}")


class Experiment:
    """Train a built-in model from tensors or use .model in a native PyTorch loop."""

    def __init__(
        self,
        kind: str = "ijepa",
        *,
        encoder: str = "vit_tiny",
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 1,
        tubelet_size: int = 2,
        pred_depth: int = 2,
        pred_embed_dim: int = 192,
        encoder_kwargs: dict | None = None,
        predictor_kwargs: dict | None = None,
        channels: int = 1,
        hidden_dim: int = 64,
        horizon: int = 1,
        projection_dim: int = 128,
        sigreg_weight: float = 0.05,
        num_proj: int = 256,
        **extra,
    ):
        _check(kind, available_jepas())
        self.kind = kind
        if kind not in ("ijepa", "vjepa", "temporal", "lejepa", "lewm"):
            self.config = dict(
                kind=kind,
                encoder=encoder,
                img_size=img_size,
                patch_size=patch_size,
                num_frames=num_frames,
                tubelet_size=tubelet_size,
                pred_depth=pred_depth,
                pred_embed_dim=pred_embed_dim,
                encoder_kwargs=encoder_kwargs,
                predictor_kwargs=predictor_kwargs,
                **extra,
            )
            self.model = create_jepa(kind, **{k: v for k, v in self.config.items() if k != "kind"})
            self.shape = getattr(self.model, "input_shape", None)
            return
        if kind == "temporal":
            self.shape = (None, channels)
            options = dict(
                channels=channels,
                **extra,
                hidden_dim=hidden_dim,
                horizon=horizon,
                sigreg_weight=sigreg_weight,
                num_proj=num_proj,
            )
            self.config = dict(kind=kind, **options)
            self.model = create_jepa(kind, **options)
            return
        _check(encoder, available_encoders())
        if patch_size < 1 or img_size < 2 * patch_size or img_size % patch_size:
            raise ValueError("img_size must be a multiple of patch_size with at least 2 patches per side")
        if kind != "vjepa":
            if num_frames != 1:
                raise ValueError("Use vjepa for multiple frames")
            tubelet_size = 1
        elif num_frames < 2 or tubelet_size < 1 or num_frames % tubelet_size:
            raise ValueError("Set num_frames >= 2 and divisible by tubelet_size")
        self.config = dict(
            kind=kind,
            encoder=encoder,
            img_size=img_size,
            patch_size=patch_size,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            pred_depth=pred_depth,
            pred_embed_dim=pred_embed_dim,
        )
        self.config.update(encoder_kwargs=encoder_kwargs, predictor_kwargs=predictor_kwargs, **extra)
        if kind == "lejepa":
            self.config.update(projection_dim=projection_dim, sigreg_weight=sigreg_weight, num_proj=num_proj)
        if kind in ("lewm", "lejepa"):
            self.config.setdefault("projector_norm", "batch")
        c = (encoder_kwargs or {}).get("in_chans", 3)
        self.shape = (c, img_size, img_size) if kind != "vjepa" else (c, num_frames, img_size, img_size)
        self.grid = dict(
            crop_size=img_size, patch_size=patch_size, num_frames=num_frames, tubelet_size=tubelet_size
        )
        model_config = self.config.copy()
        self.model = create_jepa(model_config.pop("kind"), **model_config)

    def save(self, path) -> None:
        """Export architecture and weights, without optimizer or training state."""
        payload = {"config": self.config, "weights": self.model.state_dict()}
        if hasattr(self.model, "filter_noise"):
            payload["filter_noise"] = self.model.filter_noise
        torch.save(payload, path)

    @classmethod
    def load(cls, path) -> "Experiment":
        """Rebuild a saved experiment on CPU. Custom encoders must be registered first."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = data["config"]
        if config["kind"] in ("lewm", "lejepa"):
            config.setdefault("projector_norm", "layer" if config["kind"] == "lewm" else None)
        experiment = cls(**config)
        experiment.model.load_state_dict(data["weights"])
        if "filter_noise" in data:
            experiment.model.filter_noise = data["filter_noise"]
        return experiment

    def summary(self) -> dict:
        """Return input dimensions and parameter counts, including the target network."""
        return dict(
            kind=self.kind,
            input_shape=self.shape,
            parameters=sum(p.numel() for p in self.model.parameters()),
            trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        )

    def _validate(self, x, batch_size, training=False):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
            raise TypeError("Expected a float32 tensor")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.kind == "temporal":
            minimum = self.model.horizon + 1 if training else 1
            if x.ndim != 3 or not len(x) or x.size(1) < minimum or x.size(2) != self.shape[-1]:
                raise ValueError(f"Expected (N,T,{self.shape[-1]}) with T >= {minimum}")
        elif training and self.kind == "lejepa":
            if x.ndim != 5 or not len(x) or x.size(1) < 2 or tuple(x.shape[2:]) != self.shape:
                raise ValueError(f"Pass aligned views (N,V,C,H,W), V >= 2, image shape {self.shape}")
        elif tuple(x.shape[1:]) != self.shape or not len(x):
            raise ValueError(
                f"Expected nonempty channel-first input (N, {', '.join(map(str, self.shape))}), got {tuple(x.shape)}"
            )

    def fit(
        self,
        x,
        *,
        epochs: int = 1,
        batch_size: int = 8,
        mask_ratio: float = 0.6,
        lr: float = 1e-3,
        device: str = "auto",
        output_dir: str = "runs/experiment",
        weight_decay: float = 0.04,
        amp_dtype: str = "auto",
        grad_clip: float = 1.0,
        resume: bool = False,
        progress: bool = True,
        debug: bool = False,
        seed: int = 0,
        save_every_epochs: int = 1,
        on_step=None,
        on_epoch_end=None,
        collate_fn=None,
        validation_data=None,
        callbacks=(),
        accumulate_steps=1,
        schedule_epochs=None,
        monitor=None,
        mode="min",
        optimizer=None,
        objective=None,
        log_every=20,
    ):
        """Train on tensors, a directory, Dataset or DataLoader."""
        from .training.unified import Trainer

        cfg = TrainConfig(
            output_dir=output_dir,
            device=device,
            epochs=epochs,
            amp_dtype=amp_dtype,
            grad_clip=grad_clip,
            resume=resume,
            debug=debug,
            seed=seed,
            progress=progress,
            save_every_epochs=save_every_epochs,
            accumulate_steps=accumulate_steps,
            schedule_epochs=schedule_epochs,
            monitor=monitor,
            mode=mode,
            log_every=log_every,
        )
        trainer = Trainer(
            self,
            cfg,
            callbacks=callbacks,
            lr=lr,
            weight_decay=weight_decay,
            mask_ratio=mask_ratio,
            optimizer=optimizer,
            objective=objective,
        )
        return trainer.fit(
            x,
            validation_data,
            batch_size=batch_size,
            collate_fn=collate_fn,
            on_step=on_step,
            on_epoch_end=on_epoch_end,
        )

    def get_config(self):
        from copy import deepcopy

        return deepcopy(self.config)

    def training_step(self, batch):
        from .models.contract import StepOutput

        step = getattr(self.model, "training_step", self.model)
        return StepOutput(step(batch))

    @torch.no_grad()
    def evaluate(self, data, *, batch_size=8):
        from .device import to_device
        from .training.unified import make_loader

        modes = {m: m.training for m in self.model.modules()}
        try:
            self.model.eval()
            total = {}
            count = 0
            baseline = {}
            for batch in make_loader(self, data, batch_size, False):
                batch = to_device(batch, next(self.model.parameters()).device)
                out = self.training_step(batch)
                if self.kind in ("temporal", "lewm"):
                    from .baselines import compare

                    n = len(batch["pixels"]) if isinstance(batch, dict) else len(batch)
                    if n > 1:
                        scores = compare(self, batch)
                        for key in ("model", "mean", "copy_last", "shuffled_actions"):
                            if key in scores:
                                baseline[key] = baseline.get(key, 0) + scores[key] * n
                        baseline["count"] = baseline.get("count", 0) + n
                for k, v in out.items():
                    total[k] = total.get(k, 0) + v
                count += 1
            if not count:
                raise ValueError("No evaluation batches")
            result = {k: float(v / count) for k, v in total.items()}
            if baseline:
                import warnings

                size = baseline.pop("count")
                result.update({k: v / size for k, v in baseline.items()})
                if result["model"] >= min(result["copy_last"], result["mean"]):
                    warnings.warn("Model did not beat both copy-last and mean baselines.", stacklevel=2)
                if result.get("shuffled_actions", float("inf")) <= result["model"] * 1.01:
                    warnings.warn("Shuffling actions barely affected error. Check alignment.", stacklevel=2)
            return result
        finally:
            for module, mode in modes.items():
                module.training = mode

    @torch.no_grad()
    def encode(self, data, *, batch_size=8, **kwargs):
        from .training.ijepa import _extract_pixels
        from .training.unified import dataset

        if torch.is_tensor(data) and self.kind in ("ijepa", "vjepa", "temporal", "lejepa"):
            return self.predict(data, batch_size=batch_size, **kwargs)
        modes = {m: m.training for m in self.model.modules()}
        try:
            self.model.eval()
            loader = (
                data
                if isinstance(data, DataLoader)
                else DataLoader(dataset(self, data), batch_size=batch_size)
            )
            result = []
            for batch in loader:
                x = _extract_pixels(batch)
                if self.kind == "lejepa" and x.ndim == 5:
                    x = x[:, 0]
                if self.kind in ("ijepa", "vjepa", "temporal", "lejepa"):
                    y = self.predict(x, batch_size=batch_size, **kwargs)
                else:
                    encode = getattr(self.model, "encode", None) or self.model.encoder
                    device = next(self.model.parameters()).device
                    if self.kind == "lewm" and isinstance(batch, dict):
                        y = encode({k: batch[k].to(device) for k in ("pixels", "joints") if k in batch})[
                            "emb"
                        ]
                    else:
                        y = encode(x.to(device))
                result.append(y.cpu())
            return torch.cat(result)
        finally:
            for module, mode in modes.items():
                module.training = mode

    def predict(
        self,
        x: torch.Tensor,
        *,
        batch_size: int = 8,
        pooling: Literal["mean", "max", "none"] = "mean",
        normalize: bool = False,
    ) -> torch.Tensor:
        """Return ordered CPU embeddings, optionally L2-normalized after pooling."""
        if self.kind not in ("ijepa", "vjepa", "lejepa", "temporal"):
            return self.encode(x, batch_size=batch_size)
        self._validate(x, batch_size)
        _check(pooling, ["mean", "max", "none"])
        if normalize and pooling == "none":
            raise ValueError("Choose mean or max pooling for normalization")
        enc = self.model.encoder
        modes = {m: m.training for m in enc.modules()}
        try:
            embed = Encoder(enc, device=next(enc.parameters()).device, pooling=pooling, normalize=normalize)
            return torch.cat([embed(batch).cpu() for batch in x.split(batch_size)])
        finally:
            for module, mode in modes.items():
                module.training = mode

    def debug(self, x: torch.Tensor) -> dict:
        """Inspect inference features without changing parameters or module modes."""
        from .diagnostics import embedding_stats

        return {**self.summary(), **embedding_stats(self.predict(x))}


class JEPA(Experiment):
    """High-level JEPA API. Use .model for direct PyTorch access."""


class _MergedBatches:
    def __init__(self, sampler, size):
        self.sampler = sampler
        self.size = size

    def __len__(self):
        return len(self.sampler) // self.size

    def __iter__(self):
        from itertools import islice

        indices = iter(self.sampler)
        for _ in range(len(self) - 1):
            yield list(islice(indices, self.size))
        yield list(indices)
