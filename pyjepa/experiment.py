"""Tensor-first image and video experiments with access to the native model."""
from difflib import get_close_matches
from typing import Literal

import torch
from torch.utils.data import DataLoader

from .inference import Encoder
from .masks import RandomPatchMaskCollator
from .models import available_encoders, create_jepa
from .training import train_ijepa, train_vjepa


def _check(value, choices):
    if value not in choices:
        match = get_close_matches(value, choices, n=1)
        hint = f" Did you mean {match[0]!r}?" if match else ""
        raise ValueError(f"Unknown option {value!r}.{hint} Choose from {', '.join(choices)}")


class Experiment:
    """Build an I-JEPA or V-JEPA model. Use .model for native PyTorch operations."""

    def __init__(self, kind: Literal["ijepa", "vjepa"] = "ijepa", *,
                 encoder: str = "vit_tiny", img_size: int = 224, patch_size: int = 16,
                 num_frames: int = 1, tubelet_size: int = 2, pred_depth: int = 2,
                 pred_embed_dim: int = 192):
        _check(kind, ["ijepa", "vjepa"])
        _check(encoder, available_encoders())
        if patch_size < 1 or img_size < 2 * patch_size or img_size % patch_size:
            raise ValueError("img_size must be a multiple of patch_size with at least 2 patches per side")
        if kind == "ijepa":
            if num_frames != 1:
                raise ValueError("Use vjepa for multiple frames")
            tubelet_size = 1
        elif num_frames < 2 or tubelet_size < 1 or num_frames % tubelet_size:
            raise ValueError("Set num_frames >= 2 and divisible by tubelet_size")
        self.config = dict(kind=kind, encoder=encoder, img_size=img_size, patch_size=patch_size,
                           num_frames=num_frames, tubelet_size=tubelet_size,
                           pred_depth=pred_depth, pred_embed_dim=pred_embed_dim)
        self.kind = kind
        self.shape = (3, img_size, img_size) if kind == "ijepa" else (3, num_frames, img_size, img_size)
        self.grid = dict(crop_size=img_size, patch_size=patch_size,
                         num_frames=num_frames, tubelet_size=tubelet_size)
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
        return dict(kind=self.kind, input_shape=self.shape,
                    parameters=sum(p.numel() for p in self.model.parameters()),
                    trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def _validate(self, x, batch_size):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
            raise TypeError("Expected a float32 tensor. Normalize pixels before passing them in.")
        if tuple(x.shape[1:]) != self.shape or not len(x):
            raise ValueError(f"Expected nonempty channel-first input (N, {self.shape[0]}, "
                             f"{', '.join(map(str, self.shape[1:]))}), got {tuple(x.shape)}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

    def fit(self, x: torch.Tensor, *, epochs: int = 1, batch_size: int = 8,
            mask_ratio: float = 0.6, lr: float = 1e-3, device: str = "auto",
            output_dir: str = "runs/experiment", weight_decay: float = 0.04,
            amp_dtype: str = "auto", grad_clip: float = 1.0):
        """Train on normalized RGB tensors using random patch masks. Return TrainState."""
        self._validate(x, batch_size)
        if not 0 < mask_ratio < 1 or epochs < 1:
            raise ValueError("Use 0 < mask_ratio < 1 and epochs >= 1")
        masks = RandomPatchMaskCollator([dict(ratio=mask_ratio)], **self.grid)
        loader = DataLoader(x, batch_size=batch_size, shuffle=True, collate_fn=masks)
        train = train_ijepa if self.kind == "ijepa" else train_vjepa
        return train(self.model, loader, epochs=epochs, lr=lr, device=device,
                     output_dir=output_dir, resume=False, weight_decay=weight_decay,
                     amp_dtype=amp_dtype, grad_clip=grad_clip)

    def predict(self, x: torch.Tensor, *, batch_size: int = 8,
                pooling: Literal["mean", "max", "none"] = "mean",
                normalize: bool = False) -> torch.Tensor:
        """Return ordered CPU embeddings, optionally L2-normalized after pooling."""
        self._validate(x, batch_size)
        _check(pooling, ["mean", "max", "none"])
        if normalize and pooling == "none":
            raise ValueError("Choose mean or max pooling for normalization")
        enc = self.model.encoder
        modes = {m: m.training for m in enc.modules()}
        try:
            embed = Encoder(enc, device=next(enc.parameters()).device,
                            pooling=pooling, normalize=normalize)
            return torch.cat([embed(batch).cpu() for batch in x.split(batch_size)])
        finally:
            for module, mode in modes.items():
                module.training = mode
