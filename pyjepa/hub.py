"""Model hub — ``from_pretrained`` / ``save_pretrained`` API.

Built-in presets initialize random weights. Register a HubEntry with a
weights URL or load a saved directory for trained parameters.

Caching: weights are cached under ``$PYJEPA_HOME`` (default ``~/.cache/pyjepa``).

Usage::

    model = pyjepa.from_pretrained("ijepa-vit-tiny")
    model.save_pretrained("./my_model")
    same  = pyjepa.from_pretrained("./my_model")
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from ._version import __version__

# ---------------------------------------------------------------------------
# Cache directory
# ---------------------------------------------------------------------------


def _cache_dir() -> Path:
    root = os.environ.get("PYJEPA_HOME") or os.path.expanduser("~/.cache/pyjepa")
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass
class HubEntry:
    """One registered model in the hub."""

    id: str
    family: str  # "ijepa" | "vjepa" | "lewm"
    factory: Callable[..., nn.Module]  # builder function
    factory_kwargs: dict = field(default_factory=dict)
    weights_url: Optional[str] = None
    description: str = ""

    def build(self) -> nn.Module:
        return self.factory(**self.factory_kwargs)


_REGISTRY: dict[str, HubEntry] = {}


def register_model(entry: HubEntry) -> None:
    _REGISTRY[entry.id] = entry


def list_pretrained() -> list[str]:
    """Names of all registered hub models."""
    return sorted(_REGISTRY.keys())


def hub_info(model_id: str) -> dict:
    """Return metadata for a registered model id."""
    if model_id not in _REGISTRY:
        raise KeyError(f"Unknown model id: {model_id!r}. Try {list_pretrained()}")
    e = _REGISTRY[model_id]
    return {
        "id": e.id,
        "family": e.family,
        "description": e.description,
        "weights_url": e.weights_url,
        "factory_kwargs": e.factory_kwargs,
    }


# ---------------------------------------------------------------------------
# Default registry — untrained but ready-to-use presets
# ---------------------------------------------------------------------------


def _register_defaults() -> None:
    from .models import create_jepa

    for size in ("tiny", "small", "base", "large"):
        register_model(
            HubEntry(
                id=f"ijepa-vit-{size}",
                family="ijepa",
                factory=create_jepa,
                factory_kwargs={"name": "ijepa", "encoder": f"vit_{size}", "img_size": 224},
                description=f"I-JEPA with vit_{size} encoder (untrained init).",
            )
        )
        register_model(
            HubEntry(
                id=f"vjepa-vit-{size}",
                family="vjepa",
                factory=create_jepa,
                factory_kwargs={"name": "vjepa", "encoder": f"vit_{size}", "img_size": 224, "num_frames": 16},
                description=f"V-JEPA with vit_{size} encoder, 16 frames (untrained).",
            )
        )
        register_model(
            HubEntry(
                id=f"lewm-vit-{size}",
                family="lewm",
                factory=create_jepa,
                factory_kwargs={
                    "name": "lewm",
                    "encoder": f"vit_{size}",
                    "img_size": 64,
                    "patch_size": 8,
                    "action_dim": 4,
                    "pred_depth": 4,
                    "pred_heads": 4,
                },
                description=f"LeWM (LeWorldModel) on 64x64 frames with vit_{size} (untrained).",
            )
        )


_register_defaults()


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)
    return dst


# ---------------------------------------------------------------------------
# from_pretrained / save_pretrained
# ---------------------------------------------------------------------------


def from_preset(name, **kwargs):
    """Build a randomly initialized preset without downloading weights."""
    entry = _REGISTRY[name]
    model = entry.factory(**{**entry.factory_kwargs, **kwargs})
    model._pyjepa_id = name
    model._pyjepa_family = entry.family
    model._pyjepa_overrides = kwargs
    _attach_save_pretrained(model)
    return model


def from_pretrained(model_id_or_path: str, **kwargs: Any) -> nn.Module:
    """Load a model by hub id or local directory.

    If ``model_id_or_path`` is a directory containing ``config.json`` and
    ``pytorch_model.bin``, those are used. Otherwise the id is looked up in
    the hub registry, and weights are downloaded if a URL is configured.
    """
    p = Path(model_id_or_path)
    if p.is_dir():
        return _load_local(p)

    if model_id_or_path not in _REGISTRY:
        raise KeyError(
            f"Unknown model {model_id_or_path!r}. Local directory? Hub options: {list_pretrained()}"
        )

    entry = _REGISTRY[model_id_or_path]
    if not entry.weights_url:
        warnings.warn(
            f"{entry.id} has random weights. Use from_preset() for initialization.", UserWarning, stacklevel=2
        )
    model = from_preset(model_id_or_path, **kwargs)
    if entry.weights_url:
        fname = entry.id + ".bin"
        local = _download(entry.weights_url, _cache_dir() / fname)
        sd = torch.load(local, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd)

    return model


def save_pretrained(model: nn.Module, save_dir: str | os.PathLike, *, preprocessor=None) -> Path:
    """Persist a model to a directory with a config and weights file."""
    sd_dir = Path(save_dir)
    sd_dir.mkdir(parents=True, exist_ok=True)

    if not hasattr(model, "_pyjepa_config") and not getattr(model, "_pyjepa_id", None):
        raise ValueError("Use create_jepa or a registered hub preset to save a rebuildable model")
    config = {
        "build": getattr(model, "_pyjepa_config", None),
        "preprocessor": preprocessor
        if preprocessor is not None
        else getattr(model, "_pyjepa_preprocessor", None),
        "pyjepa_version": __version__,
        "overrides": getattr(model, "_pyjepa_overrides", {}),
        "model_class": type(model).__name__,
        "model_id": getattr(model, "_pyjepa_id", None),
        "family": getattr(model, "_pyjepa_family", None),
    }
    (sd_dir / "config.json").write_text(json.dumps(config, indent=2))
    from .utils.checkpoint import save_checkpoint

    save_checkpoint(sd_dir / "pytorch_model.bin", model.state_dict())
    return sd_dir


def _load_local(path: Path) -> nn.Module:
    config_path = path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No config.json found at {path}")
    config = json.loads(config_path.read_text())
    model_id = config.get("model_id")
    if config.get("build"):
        from .models import create_jepa

        options = config["build"]
        if options["name"] in ("lewm", "lejepa"):
            options.setdefault("projector_norm", "layer" if options["name"] == "lewm" else None)
        model = create_jepa(**options)
    elif model_id in _REGISTRY:
        model = from_preset(model_id, **config.get("overrides", {}))
    else:
        raise ValueError("Missing model build config and registered hub ID")
    model._pyjepa_preprocessor = config.get("preprocessor")
    sd = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    _attach_save_pretrained(model)
    model._pyjepa_id = model_id  # type: ignore[attr-defined]
    return model


def _attach_save_pretrained(model: nn.Module) -> None:
    """Monkey-patch a bound ``save_pretrained`` onto the model instance."""

    def _bound(save_dir: str | os.PathLike) -> Path:
        return save_pretrained(model, save_dir)

    if not hasattr(model, "save_pretrained"):
        model.save_pretrained = _bound  # type: ignore[attr-defined]
