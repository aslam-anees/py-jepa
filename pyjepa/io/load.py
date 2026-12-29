"""Local, data-only model imports. Never extract uploaded archives."""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path, PurePosixPath

import torch
import yaml

LIMIT = 2 << 30
CONFIG_LIMIT = 2 << 20
WEIGHTS = (
    "checkpoints/best.pt",
    "ckpt-best.pt",
    "best.pt",
    "checkpoints/last.pt",
    "ckpt-latest.pt",
    "last.pt",
    "model.pt",
    "pytorch_model.bin",
    "model.safetensors",
)
CONFIGS = ("config.json", "config.yaml")


class ModelError(ValueError):
    """Model information is missing, inconsistent or unsafe."""


def _archive(path):
    with zipfile.ZipFile(path) as archive:
        entries = {}
        total = 0
        for item in archive.infolist():
            name = item.filename
            parts = PurePosixPath(name).parts
            if not parts or name.startswith("/") or ".." in parts or "\\" in name or ":" in name:
                raise ModelError("Unsafe archive path")
            total += item.file_size
            if total > LIMIT:
                raise ModelError("Archive exceeds the unpacked size limit")
            key = "/".join(parts[-2:]) if len(parts) > 1 and parts[-2] == "checkpoints" else parts[-1]
            if key not in CONFIGS + WEIGHTS:
                continue
            if key in entries:
                raise ModelError("Duplicate model file")
            if key in CONFIGS and item.file_size > CONFIG_LIMIT:
                raise ModelError("Oversized config")
            entries[key] = item
        config = next((yaml.safe_load(archive.read(entries[k])) for k in CONFIGS if k in entries), {})
        for key in WEIGHTS:
            if key in entries:
                return key, archive.read(entries[key]), config
    raise ModelError("No supported weights in archive")


def _read(path):
    cfg = {}
    if path.is_dir():
        for name in CONFIGS:
            file = path / name
            if file.is_file():
                if file.stat().st_size > CONFIG_LIMIT:
                    raise ModelError("Oversized config")
                cfg = yaml.safe_load(file.read_bytes()) or {}
                break
        path = next((path / name for name in WEIGHTS if (path / name).is_file()), None)
        if path is None:
            raise ModelError("No checkpoint in this run yet")
    if path.stat().st_size > LIMIT:
        raise ModelError("File exceeds size limit")
    if path.suffix.lower() == ".zip":
        return _archive(path)
    return path.name, path.read_bytes(), cfg


def _decode(name, data):
    if name.endswith(".safetensors"):
        try:
            from safetensors.torch import load
        except ImportError as e:
            raise ImportError('Install with pip install "pyjepa[export]"') from e
        length = int.from_bytes(data[:8], "little")
        if length > CONFIG_LIMIT:
            raise ModelError("Oversized tensor metadata")
        metadata = json.loads(data[8 : 8 + length]).get("__metadata__", {})
        return {"weights": load(data), "config": json.loads(metadata.get("pyjepa", "{}"))}
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise ModelError("Upgrade torch to 2.6 or newer for restricted loading")
    stream = io.BytesIO(data)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            if sum(i.file_size for i in archive.infolist()) > LIMIT:
                raise ModelError("Oversized checkpoint")
            if any(i.filename.endswith("/constants.pkl") for i in archive.infolist()):
                raise ModelError("TorchScript programs are not model weights")
        stream.seek(0)
    try:
        return torch.load(stream, map_location="cpu", weights_only=True)
    except Exception as e:
        raise ModelError("Cannot read safely. Supply only tensors and build settings.") from e


def open_model(source, **options):
    """Rebuild a local model or registered hub preset. Supply factory options for bare weights."""
    from ..hub import from_pretrained, list_pretrained
    from ..models import create_jepa

    path = Path(source)
    if not path.exists() and str(source) in list_pretrained():
        model = from_pretrained(str(source), **options)
    else:
        name, data, meta = _read(path)
        payload = _decode(name, data)
        if not isinstance(payload, dict) or not isinstance(meta, dict):
            raise ModelError("Expected a model dictionary")
        config = meta.get("build") or meta.get("model") or meta
        if "weights" in payload and payload.get("config"):
            config = payload["config"]
        config = payload.get("build") or config
        state = next(
            (payload[k] for k in ("model", "weights", "state_dict") if isinstance(payload.get(k), dict)),
            payload,
        )
        state = {
            k.removeprefix("module.").removeprefix("_orig_mod."): v
            for k, v in state.items()
            if isinstance(k, str) and torch.is_tensor(v)
        }
        if not state:
            raise ModelError("No model tensors found")
        if not config and not options:
            raise ModelError("Bare weights need name, encoder, img_size and patch_size")
        if not isinstance(config, dict):
            raise ModelError("Invalid model settings")
        config = {**config, **options}
        family = config.pop("kind", None) or config.pop("name", "ijepa")
        if family == "lewm" and "projector.net.1.running_mean" not in state:
            config.setdefault("projector_norm", "layer")
        if family == "lejepa" and "projector.3.weight" not in state:
            config.setdefault("projector_norm", None)
        try:
            model = create_jepa(family, **config)
            model.load_state_dict(state)
        except (TypeError, KeyError, RuntimeError, ValueError) as e:
            raise ModelError(
                "Check architecture and mismatched layers. " + " ".join(str(e).splitlines()[:4])[:650]
            ) from e
        if "filter_noise" in payload:
            model.filter_noise = payload["filter_noise"]
        model._pyjepa_preprocessor = meta.get("preprocessor")
    cfg = getattr(model, "_pyjepa_config", {})
    model.summary_info = dict(
        kind=cfg.get("name"),
        img_size=cfg.get("img_size"),
        action_dim=cfg.get("action_dim"),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    logging.getLogger("pyjepa").info("Opened %s", model.summary_info)
    return model.eval()
