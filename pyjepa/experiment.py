"""Tensor-first experiments with access to the native model."""

from __future__ import annotations

from difflib import get_close_matches
from typing import Literal

import torch
from torch.utils.data import DataLoader

from .inference import Encoder
from .masks import RandomPatchMaskCollator
from .models import available_encoders,available_jepas, create_jepa
from .training import IJEPAConfig, IJEPATrainer, ObjectiveTrainer, TrainConfig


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
        _check(kind,available_jepas())
        self.kind = kind
        if kind not in ("ijepa","vjepa","temporal","lejepa","lewm"):
            self.config=dict(kind=kind,encoder=encoder,img_size=img_size,patch_size=patch_size,
                num_frames=num_frames,tubelet_size=tubelet_size,pred_depth=pred_depth,
                pred_embed_dim=pred_embed_dim,encoder_kwargs=encoder_kwargs,predictor_kwargs=predictor_kwargs,**extra)
            self.model=create_jepa(kind,**{k:v for k,v in self.config.items() if k!="kind"})
            self.shape=getattr(self.model,"input_shape",None)
            return
        if kind == "temporal":
            self.shape = (None, channels)
            options = dict(
                channels=channels,**extra,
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
        self.config.update(encoder_kwargs=encoder_kwargs, predictor_kwargs=predictor_kwargs,**extra)
        if kind == "lejepa":
            self.config.update(projection_dim=projection_dim, sigreg_weight=sigreg_weight, num_proj=num_proj)
        c = (encoder_kwargs or {}).get("in_chans", 3)
        self.shape = (c, img_size, img_size) if kind != "vjepa" else (c, num_frames, img_size, img_size)
        self.grid = dict(
            crop_size=img_size, patch_size=patch_size, num_frames=num_frames, tubelet_size=tubelet_size
        )
        model_config = self.config.copy()
        self.model = create_jepa(model_config.pop("kind"), **model_config)

    def save(self, path) -> None:
        """Export architecture and weights, without optimizer or training state."""
        torch.save({"config": self.config, "weights": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "Experiment":
        """Rebuild a saved experiment on CPU. Custom encoders must be registered first."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        experiment = cls(**data["config"])
        experiment.model.load_state_dict(data["weights"])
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
        x: torch.Tensor,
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
        validation_data: torch.Tensor | None = None,
    ):
        """Train through epochs. LeJEPA takes paired views and temporal takes (N,T,C)."""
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
        )
        masked = self.kind in ("ijepa", "vjepa")
        if masked and collate_fn is None:
            if not 0 < mask_ratio < 1:
                raise ValueError("Use 0 < mask_ratio < 1")
            collate_fn = RandomPatchMaskCollator([dict(ratio=mask_ratio)], **self.grid)

        def loader(data, shuffle):
            self._validate(data, batch_size, training=True)
            if not masked and min(len(data), batch_size) < 2:
                raise ValueError("SIGReg needs at least two samples per batch")
            # Merge a singleton tail into the preceding batch for SIGReg.
            if not masked and len(data) % batch_size == 1:
                sampler = torch.utils.data.RandomSampler(data) if shuffle else range(len(data))
                return DataLoader(
                    data, batch_sampler=_MergedBatches(sampler, batch_size), collate_fn=collate_fn
                )
            return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)

        train = loader(x, True)
        val = loader(validation_data, False) if validation_data is not None else None
        if masked:
            options = IJEPAConfig(lr=lr, weight_decay=weight_decay, warmup_epochs=min(15, epochs // 10))
            trainer = IJEPATrainer(self.model, cfg, options, iterations_per_epoch=len(train))
        else:
            trainer = ObjectiveTrainer(self.model, cfg, lr=lr, weight_decay=weight_decay)
        if on_step is not None:
            trainer.on_step(on_step)
        if on_epoch_end is not None:
            trainer.on_epoch_end(on_epoch_end)
        return trainer.fit(train, val)

    def predict(
        self,
        x: torch.Tensor,
        *,
        batch_size: int = 8,
        pooling: Literal["mean", "max", "none"] = "mean",
        normalize: bool = False,
    ) -> torch.Tensor:
        """Return ordered CPU embeddings, optionally L2-normalized after pooling."""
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
