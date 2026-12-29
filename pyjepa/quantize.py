"""Quantization utilities — INT8 dynamic & static.

PyTorch's quantization stack is powerful but the API is intimidating. We expose
two sensible defaults:

* :func:`dynamic_quantize` — best for transformers / linear-heavy models.
  Activations are quantized on the fly; no calibration data needed.
* :func:`static_quantize`  — best for CNNs / fixed-shape models. Requires a
  small calibration loader.

Both return a CPU-only INT8 model. For CUDA quantization, see ``bitsandbytes`` or
``torchao`` — we deliberately stay inside the stable PyTorch surface.
"""

from __future__ import annotations
from copy import deepcopy

from typing import Iterable, Optional

import torch
import torch.nn as nn

from .device.backend import get_device
from .utils.logging import get_logger

logger = get_logger()


def dynamic_quantize(
    model: nn.Module,
    layers: Optional[Iterable[type[nn.Module]]] = None,
    dtype: torch.dtype = torch.qint8,
) -> nn.Module:
    """Dynamic INT8 quantization (linear layers only by default).

    Args:
        model: any ``nn.Module`` on CPU.
        layers: which layer types to quantize. Defaults to ``{Linear}``.
        dtype: ``torch.qint8`` (default) or ``torch.quint8``.

    Returns:
        A quantized copy on CPU. The original model is unchanged.
    """
    if layers is None:
        layers = {nn.Linear}
    layers = set(layers)
    model = deepcopy(model).eval().cpu()
    qmodel = torch.ao.quantization.quantize_dynamic(model, layers, dtype=dtype)
    logger.info(
        f"dynamic quantization complete: {sum(1 for _ in qmodel.modules())} modules"
    )
    return qmodel


def static_quantize(
    model: nn.Module,
    calibration_loader: Iterable,
    backend: str = "fbgemm",
    num_calibration_batches: int = 16,
) -> nn.Module:
    """Static INT8 quantization with calibration.

    Args:
        model: ``nn.Module`` to quantize (on CPU, in eval mode).
        calibration_loader: iterable of representative inputs.
        backend: ``"fbgemm"`` (x86) or ``"qnnpack"`` (ARM/mobile).
        num_calibration_batches: how many batches to feed through for stats.
    """
    torch.backends.quantized.engine = backend
    model = deepcopy(model).eval().cpu()
    model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    prepared = torch.ao.quantization.prepare(model, inplace=False)

    logger.info(f"calibrating on up to {num_calibration_batches} batches...")
    with torch.no_grad():
        for i, batch in enumerate(calibration_loader):
            if i >= num_calibration_batches:
                break
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            if isinstance(batch, dict):
                batch = next(iter(batch.values()))
            prepared(batch)

    qmodel = torch.ao.quantization.convert(prepared, inplace=False)
    logger.info("static quantization complete.")
    return qmodel


def size_mb(model: nn.Module) -> float:
    """Return on-disk size in MB after a torch.save round-trip."""
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / (1024 * 1024)


def compare_sizes(original: nn.Module, quantized: nn.Module) -> dict:
    """Compute compression ratio between an fp32 model and its quantized form."""
    o = size_mb(original)
    q = size_mb(quantized)
    return {
        "fp32_mb": round(o, 2),
        "int8_mb": round(q, 2),
        "ratio":   round(o / q, 2) if q > 0 else None,
        "saved_mb": round(o - q, 2),
    }
