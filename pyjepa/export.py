"""Export models to production formats: ONNX, TorchScript, SafeTensors.

These are the formats your DevOps team will actually deploy. The functions
auto-detect input shapes from the model when possible, and fall back to a
user-supplied example input.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .utils.logging import get_logger

logger = get_logger()


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


def to_pt2(model: nn.Module, output_path: str | Path, example_input: torch.Tensor) -> Path:
    """Save a fixed-shape inference graph for torch.export.load()."""
    if not hasattr(torch.export, "save"):
        raise ValueError("Install a PyTorch version with torch.export.save for PT2 export")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = deepcopy(model).cpu().eval()
    program = torch.export.export(module, (example_input.detach().cpu(),))
    torch.export.save(program, str(path))
    return path


def to_onnx(
    model: nn.Module,
    output_path: str | Path,
    example_input: Optional[torch.Tensor] = None,
    input_shape: Optional[Sequence[int]] = None,
    opset_version: int = 17,
    dynamic_axes: Optional[dict] = None,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("output",),
) -> Path:
    """Export a model to ONNX.

    Either ``example_input`` or ``input_shape`` must be provided.
    ``dynamic_axes`` defaults to ``{"input": {0: "batch"}, "output": {0: "batch"}}``.
    """
    if example_input is None:
        if input_shape is None:
            raise ValueError("Provide either example_input or input_shape.")
        example_input = torch.randn(*input_shape)

    if dynamic_axes is None:
        dynamic_axes = {
            input_names[0]: {0: "batch"},
            output_names[0]: {0: "batch"},
        }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = deepcopy(model).eval().cpu()
    example_input = example_input.cpu()

    torch.onnx.export(
        model,
        example_input,
        str(output_path),
        opset_version=opset_version,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    logger.info(f"exported ONNX -> {output_path}  ({output_path.stat().st_size / 1024 / 1024:.1f} MB)")
    return output_path


# ---------------------------------------------------------------------------
# TorchScript
# ---------------------------------------------------------------------------


def to_torchscript(
    model: nn.Module,
    output_path: str | Path,
    method: str = "trace",
    example_input: Optional[torch.Tensor] = None,
    input_shape: Optional[Sequence[int]] = None,
) -> Path:
    """Export to TorchScript via tracing or scripting.

    Tracing requires an example input; scripting requires the model to be
    fully script-compatible (no dynamic Python control flow).
    """
    if method in ("trace", "script") and not hasattr(torch.jit, method):
        raise ValueError(f"This PyTorch build lacks torch.jit.{method}. Use to_pt2 or --format pt2.")
    if method not in ("trace", "script"):
        raise ValueError("method must be 'trace' or 'script'")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = deepcopy(model).eval().cpu()

    if method == "trace":
        if example_input is None:
            if input_shape is None:
                raise ValueError("trace requires example_input or input_shape.")
            example_input = torch.randn(*input_shape)
        traced = torch.jit.trace(model, example_input.cpu(), strict=False)
        traced.save(str(output_path))
    else:
        scripted = torch.jit.script(model)
        scripted.save(str(output_path))

    logger.info(f"exported TorchScript ({method}) -> {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# SafeTensors (optional)
# ---------------------------------------------------------------------------


def to_safetensors(model: nn.Module, output_path: str | Path) -> Path:
    """Export a state dict to SafeTensors.

    Requires ``safetensors`` to be installed.
    """
    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise ImportError("safetensors is not installed. Run: pip install safetensors") from e
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    import json

    metadata = {"pyjepa": json.dumps(getattr(model, "_pyjepa_config", {}))}
    save_file(state, str(output_path), metadata=metadata)
    logger.info(f"exported SafeTensors -> {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# CoreML (Apple Silicon deployment, optional)
# ---------------------------------------------------------------------------


def to_coreml(
    model: nn.Module,
    output_path: str | Path,
    example_input: Optional[torch.Tensor] = None,
    input_shape: Optional[Sequence[int]] = None,
) -> Path:
    """Export to CoreML for Apple device deployment (iOS, macOS).

    Requires ``coremltools`` to be installed.
    """
    try:
        if not hasattr(torch.jit, "trace"):
            raise ValueError("CoreML conversion requires a PyTorch build with torch.jit.trace")
        import coremltools as ct
    except ImportError as e:
        raise ImportError("coremltools is not installed. Run: pip install coremltools") from e

    if example_input is None:
        if input_shape is None:
            raise ValueError("CoreML export requires example_input or input_shape.")
        example_input = torch.randn(*input_shape)

    model = deepcopy(model).eval().cpu()
    traced = torch.jit.trace(model, example_input.cpu(), strict=False)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=example_input.shape)],
    )
    output_path = Path(output_path)
    mlmodel.save(str(output_path))
    logger.info(f"exported CoreML -> {output_path}")
    return output_path
