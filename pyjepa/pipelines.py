"""High-level inference pipelines — the one-liner API.

The transformers library popularized ``pipeline("sentiment-analysis")``. We do
the same for JEPA tasks. The goal: a new user can produce a useful embedding
in three lines of Python without ever reading a config.

Usage::

    import pyjepa
    pipe = pyjepa.pipeline("feature-extraction", model="ijepa-vit-tiny")
    feats = pipe(image)                       # (1, D) tensor

    pipe = pyjepa.pipeline("video-embedding", model="vjepa-vit-tiny")
    feats = pipe(video_tensor)                # (1, D) tensor

    pipe = pyjepa.pipeline("world-model-rollout", model="lewm-vit-tiny")
    states = pipe(initial_obs, actions=action_seq)   # (T, D) tensor

Pipelines own model loading, preprocessing, device placement, and dtype
handling — so the user does none of it.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn

from .device.backend import get_device

# ---------------------------------------------------------------------------
# Base pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """Common machinery: model + device + preprocess + postprocess."""

    task: str = "base"

    def __init__(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        preprocessor=None,
    ) -> None:
        self.device = get_device(device) if isinstance(device, (str, type(None))) else device
        self.dtype = dtype or torch.float32
        self.preprocessor = preprocessor
        param = next(model.parameters(), None)
        if param is not None and (param.device != self.device or param.dtype != self.dtype):
            from copy import deepcopy

            model = deepcopy(model).to(device=self.device, dtype=self.dtype)
        self.model = model

    @contextmanager
    def _inference(self):
        modes = {m: m.training for m in self.model.modules()}
        try:
            yield self.model.eval()
        finally:
            for m, mode in modes.items():
                m.training = mode

    def _images(self, x):
        from .data.transforms import IMAGENET_MEAN, IMAGENET_STD, pixel_float

        config = self.preprocessor
        if config is None and x.dtype != torch.uint8:
            return x.to(device=self.device, dtype=self.dtype)
        config = config or {}
        size = config.get("size", getattr(getattr(self.model, "backbone", self.model), "input_size", None))
        x = pixel_float(x)
        if size:
            x = torch.nn.functional.interpolate(
                x, size=size, mode="bilinear", align_corners=False, antialias=True
            )
        if config.get("normalize", True):
            mean = x.new_tensor(config.get("mean", IMAGENET_MEAN)).view(1, -1, 1, 1)
            std = x.new_tensor(config.get("std", IMAGENET_STD)).view(1, -1, 1, 1)
            x = (x - mean) / std
        return x.to(device=self.device, dtype=self.dtype)

    def preprocess(self, inputs: Any) -> torch.Tensor:
        """Default: assume the user gave us a tensor or list/numpy array."""
        if isinstance(inputs, torch.Tensor):
            x = inputs
        else:
            x = torch.as_tensor(inputs)
        return x.to(self.device, dtype=self.dtype)

    def forward(self, x: torch.Tensor) -> Any:
        raise NotImplementedError

    def postprocess(self, out: Any) -> Any:
        return out

    @torch.no_grad()
    def __call__(self, inputs: Any, **kwargs: Any) -> Any:
        x = self.preprocess(inputs)
        with self._inference():
            out = self.forward(x, **kwargs)
        return self.postprocess(out)


# ---------------------------------------------------------------------------
# Image feature extraction
# ---------------------------------------------------------------------------


class FeatureExtractionPipeline(Pipeline):
    """Embed an image (or batch of images) into a dense vector.

    Accepts (C, H, W), (B, C, H, W), or HWC numpy uint8 arrays.
    Output is (B, D) float32 on CPU.
    """

    task = "feature-extraction"

    def preprocess(self, inputs: Any) -> torch.Tensor:
        x = inputs
        if hasattr(x, "convert"):
            import numpy as np

            x = np.array(x.convert("RGB"))
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
            if x.ndim == 3 and x.shape[-1] in (1, 3):
                x = x.permute(2, 0, 1)
            elif x.ndim == 4 and x.shape[-1] in (1, 3):
                x = x.permute(0, 3, 1, 2)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return self._images(x)

    def forward(self, x: torch.Tensor, pool: str = "mean") -> torch.Tensor:
        feats = self.model(x)  # (B, N, D) or (B, D)
        if feats.ndim == 3:
            if pool == "mean":
                feats = feats.mean(dim=1)
            elif pool == "cls":
                feats = feats[:, 0]
            elif pool == "max":
                feats = feats.amax(1)
            elif pool != "none":
                raise ValueError(f"Unknown pooling {pool}")
        return feats

    def postprocess(self, out: torch.Tensor) -> torch.Tensor:
        return out.detach().cpu().float()


# ---------------------------------------------------------------------------
# Video embedding
# ---------------------------------------------------------------------------


class VideoEmbeddingPipeline(Pipeline):
    """Embed a video clip into a dense vector.

    Input: (T, C, H, W) or (B, T, C, H, W). Internally permuted to (B, C, T, H, W)
    expected by V-JEPA-style encoders.
    """

    task = "video-embedding"

    def preprocess(self, inputs: Any) -> torch.Tensor:
        x = torch.as_tensor(inputs)
        if x.ndim == 4:  # (T, C, H, W)
            x = x.unsqueeze(0)
        # (B, T, C, H, W) → (B, C, T, H, W)
        return self._images(x.flatten(0, 1)).unflatten(0, x.shape[:2]).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model(x)
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        return feats

    def postprocess(self, out: torch.Tensor) -> torch.Tensor:
        return out.detach().cpu().float()


# ---------------------------------------------------------------------------
# World-model rollout
# ---------------------------------------------------------------------------


class WorldModelRolloutPipeline(Pipeline):
    """Run an LeWM forward in latent space for an action sequence.

    Input:
        initial_obs: (C, H, W) image
        actions:     (T, action_dim) tensor of future actions
    Returns:
        states: (T+1, D) predicted latent trajectory (incl. initial encoding)
    """

    task = "world-model-rollout"

    def __init__(self, model: nn.Module, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        if not hasattr(model, "encoder") or not hasattr(model, "predictor"):
            raise ValueError("world-model-rollout requires an LeWM-style model")

    @torch.no_grad()
    def __call__(self, initial_obs: Any, actions: Any) -> torch.Tensor:  # noqa: D401
        from .inference.rollout import rollout_latent

        from .data.transforms import pixel_float

        obs = self.preprocess(pixel_float(torch.as_tensor(initial_obs)))
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if obs.ndim == 4:
            obs = obs.unsqueeze(1)
        acts = self.preprocess(actions)
        if acts.ndim == 2:
            acts = acts.unsqueeze(0)
        with self._inference():
            return rollout_latent(self.model, {"pixels": obs}, acts, self.model.history_size).cpu()


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

_TASK_REGISTRY: dict[str, type[Pipeline]] = {
    "feature-extraction": FeatureExtractionPipeline,
    "image-embedding": FeatureExtractionPipeline,
    "video-embedding": VideoEmbeddingPipeline,
    "world-model-rollout": WorldModelRolloutPipeline,
}


def available_pipelines() -> list[str]:
    """All registered pipeline tasks."""
    return sorted(_TASK_REGISTRY.keys())


def pipeline(
    task: str,
    model: Optional[Union[str, nn.Module]] = None,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs: Any,
) -> Pipeline:
    """Create a high-level inference pipeline.

    Args:
        task: one of :func:`available_pipelines`.
        model: either a model instance, a registered preset name, or a hub id
            understood by :func:`pyjepa.hub.from_pretrained`.
        device: optional device override (auto-detected by default).
        dtype: optional dtype override.
        **kwargs: forwarded to the underlying ``Pipeline`` subclass.

    Returns:
        A callable :class:`Pipeline` instance.
    """
    if task not in _TASK_REGISTRY:
        raise ValueError(f"Unknown task {task!r}. Available: {available_pipelines()}")
    cls = _TASK_REGISTRY[task]

    if model is None:
        raise ValueError("pipeline() requires a model name or instance")

    if isinstance(model, (str, Path)):
        from .hub import from_pretrained

        model_obj = from_pretrained(model)
    else:
        model_obj = model

    kwargs.setdefault("preprocessor", getattr(model_obj, "_pyjepa_preprocessor", None))
    if cls is not WorldModelRolloutPipeline and hasattr(model_obj, "encoder"):
        model_obj = getattr(model_obj, "encoder", model_obj)
    return cls(model_obj, device=device, dtype=dtype, **kwargs)
