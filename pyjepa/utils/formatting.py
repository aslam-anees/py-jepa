"""Pretty-printing utilities for CLI, training output, and model summaries.

All output is plain-text — no external dependency on rich/colorama.
Works identically on macOS Terminal, Windows CMD/PowerShell, and Linux shells.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Terminal width
# ---------------------------------------------------------------------------

def _term_width() -> int:
    """Get terminal width, defaulting to 80 if undetectable."""
    try:
        return shutil.get_terminal_size().columns
    except Exception:
        return 80


# ---------------------------------------------------------------------------
# Box drawing
# ---------------------------------------------------------------------------

def _hrule(width: int = 0, char: str = "-") -> str:
    return char * (width or _term_width())


def _center(text: str, width: int = 0) -> str:
    w = width or _term_width()
    return text.center(w)


def _banner(title: str, subtitle: str = "", width: int = 0) -> str:
    """Draw a clean bordered banner."""
    w = width or min(_term_width(), 76)
    lines = [
        _hrule(w, "="),
        _center(title, w),
    ]
    if subtitle:
        lines.append(_center(subtitle, w))
    lines.append(_hrule(w, "="))
    return "\n".join(lines)


def _kv_table(rows: Sequence[tuple[str, str]], indent: int = 2, col_sep: int = 2) -> str:
    """Aligned key-value table. Each row is (key, value)."""
    if not rows:
        return ""
    max_key = max(len(k) for k, _ in rows)
    prefix = " " * indent
    lines = []
    for k, v in rows:
        lines.append(f"{prefix}{k:<{max_key}}{' ' * col_sep}{v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model summary  (inspired by torchinfo, but zero-dependency)
# ---------------------------------------------------------------------------

def _count_params(module: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


def _human_count(n: int) -> str:
    """Convert parameter count to human-readable string."""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _human_bytes(b: int) -> str:
    """Convert bytes to human-readable string."""
    if b >= 1 << 30:
        return f"{b / (1 << 30):.2f} GB"
    if b >= 1 << 20:
        return f"{b / (1 << 20):.1f} MB"
    if b >= 1 << 10:
        return f"{b / (1 << 10):.1f} KB"
    return f"{b} B"


def model_summary(
    model: nn.Module,
    input_size: Optional[tuple] = None,
    depth: int = 2,
    show_dtypes: bool = False,
) -> str:
    """Generate a clean model summary table.

    Args:
        model: PyTorch module to summarize.
        input_size: optional input shape (used for display only, no forward pass).
        depth: how many levels of submodules to show.
        show_dtypes: include parameter dtypes in the output.

    Returns:
        Formatted string ready for print().

    Example::

        from pyjepa.utils.formatting import model_summary
        print(model_summary(my_model))
    """
    w = min(_term_width(), 90)
    lines: list[str] = []

    # Header
    model_name = model.__class__.__name__
    lines.append(_hrule(w, "="))
    lines.append(f" {model_name}")
    lines.append(_hrule(w, "-"))

    # Column widths
    name_w = 40
    params_w = 16
    shape_w = max(w - name_w - params_w - 6, 10)

    header = f" {'Layer':<{name_w}} {'Output Shape':<{shape_w}} {'Params':>{params_w}}"
    lines.append(header)
    lines.append(_hrule(w, "-"))

    # Walk modules
    def _walk(module: nn.Module, prefix: str, current_depth: int):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            indent = "  " * current_depth
            display_name = f"{indent}{name} ({child.__class__.__name__})"
            if len(display_name) > name_w:
                display_name = display_name[: name_w - 3] + "..."

            child_train, child_total = _count_params(child)
            param_str = _human_count(child_total) if child_total > 0 else "--"
            if child_train < child_total and child_total > 0:
                param_str += f" ({_human_count(child_train)} train)"

            # Try to get output shape from first parameter
            shape_str = "--"
            first_param = next(child.parameters(), None)
            if first_param is not None and show_dtypes:
                shape_str = str(first_param.dtype).replace("torch.", "")

            line = f" {display_name:<{name_w}} {shape_str:<{shape_w}} {param_str:>{params_w}}"
            lines.append(line)

            if current_depth < depth - 1:
                _walk(child, full_name, current_depth + 1)

    _walk(model, "", 0)

    # Footer
    lines.append(_hrule(w, "="))
    trainable, total = _count_params(model)
    frozen = total - trainable

    lines.append(f" Total params:     {total:>14,}  ({_human_count(total)})")
    lines.append(f" Trainable params: {trainable:>14,}  ({_human_count(trainable)})")
    if frozen > 0:
        lines.append(f" Frozen params:    {frozen:>14,}  ({_human_count(frozen)})")

    # Estimate memory
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_bytes = param_bytes + buffer_bytes
    lines.append(f" Est. size:        {_human_bytes(total_bytes):>14}")
    lines.append(_hrule(w, "-"))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Training progress display
# ---------------------------------------------------------------------------

class ProgressLine:
    """Single-line training progress indicator.

    Prints a compact, overwriting progress line during training.
    Falls back to line-by-line output when stdout is not a TTY
    (e.g. piped to a file or in CI).

    Example::

        progress = ProgressLine(total_steps=1000, prefix="train")
        for i in range(1000):
            progress.update(i + 1, loss=0.5, lr=1e-3)
        progress.close()
    """

    def __init__(
        self,
        total_steps: int,
        prefix: str = "train",
        bar_width: int = 20,
    ):
        self.total = total_steps
        self.prefix = prefix
        self.bar_width = bar_width
        self.is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self._t0 = time.time()
        self._last_print = 0.0

    def update(self, step: int, **metrics: float) -> None:
        """Update the progress display. Throttled to ~10 Hz on TTY."""
        now = time.time()
        if self.is_tty and (now - self._last_print) < 0.1 and step < self.total:
            return
        self._last_print = now

        frac = step / max(self.total, 1)
        filled = int(self.bar_width * frac)
        bar = "#" * filled + "-" * (self.bar_width - filled)
        pct = f"{100 * frac:5.1f}%"

        elapsed = now - self._t0
        if step > 0:
            eta = elapsed / step * (self.total - step)
            eta_str = _format_time(eta)
        else:
            eta_str = "--:--"

        parts = [f"{self.prefix} [{bar}] {pct}"]
        parts.append(f"step {step}/{self.total}")
        parts.append(f"elapsed {_format_time(elapsed)}")
        parts.append(f"eta {eta_str}")

        for k, v in metrics.items():
            if isinstance(v, float):
                if abs(v) < 0.001 or abs(v) > 1e5:
                    parts.append(f"{k}={v:.3e}")
                else:
                    parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")

        line = " | ".join(parts)

        if self.is_tty:
            w = _term_width()
            if len(line) > w:
                line = line[: w - 3] + "..."
            sys.stdout.write(f"\r{line}")
            sys.stdout.flush()
        else:
            print(line)

    def close(self, **final_metrics: float) -> None:
        """Finalize progress — print a newline and optional summary."""
        if self.is_tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if final_metrics:
            parts = [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in final_metrics.items()]
            print(f"  => {' | '.join(parts)}")


def _format_time(seconds: float) -> str:
    """Format seconds into mm:ss or hh:mm:ss."""
    if seconds < 0:
        return "--:--"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Device info display
# ---------------------------------------------------------------------------

def format_device_info(info) -> str:
    """Format a DeviceInfo object into a professional multi-line display."""
    w = min(_term_width(), 76)
    lines = [_banner("pyjepa -- Hardware Report", width=w)]

    rows = [
        ("Device:", str(info.device)),
        ("Backend:", info.backend),
        ("Name:", info.name),
        ("Platform:", info.platform),
        ("PyTorch:", info.torch_version),
    ]
    if info.total_memory_mb:
        rows.append(("Memory:", f"{info.total_memory_mb} MB ({info.total_memory_mb / 1024:.1f} GB)"))
    rows.extend([
        ("BFloat16:", "yes" if info.supports_bf16 else "no"),
        ("Float16:", "yes" if info.supports_fp16 else "no"),
        ("SDPA:", "yes" if info.supports_sdpa else "no"),
        ("torch.compile:", "yes" if info.supports_compile else "no"),
    ])

    lines.append(_kv_table(rows))

    # Add recommendations
    lines.append("")
    lines.append("  Recommendations:")
    if info.backend == "mps":
        lines.append("    - Use amp_dtype='float32' (MPS autocast is experimental)")
        lines.append("    - Set compile_model=False (MPS has graph-break issues)")
        lines.append("    - pin_memory=False in DataLoader (not supported on MPS)")
    elif info.backend == "cuda":
        amp = "bfloat16" if info.supports_bf16 else "float16"
        lines.append(f"    - Use amp_dtype='{amp}' for best throughput")
        lines.append("    - Set compile_model=True for up to 30% speedup")
        lines.append("    - pin_memory=True in DataLoader")
    else:
        lines.append("    - CPU training is slow; use for testing only")
        lines.append("    - Set amp_dtype='float32' (no autocast benefit on CPU)")

    lines.append(_hrule(w, "-"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Training summary
# ---------------------------------------------------------------------------

def format_train_summary(
    model_name: str,
    total_params: int,
    device: str,
    epochs: int,
    total_steps: int,
    elapsed: float,
    final_metrics: dict[str, float],
    output_dir: str,
) -> str:
    """Format end-of-training summary."""
    w = min(_term_width(), 76)
    lines = [_banner("Training Complete", width=w)]

    rows = [
        ("Model:", model_name),
        ("Parameters:", f"{total_params:,} ({_human_count(total_params)})"),
        ("Device:", device),
        ("Epochs:", str(epochs)),
        ("Total steps:", f"{total_steps:,}"),
        ("Wall time:", _format_time(elapsed)),
        ("Steps/sec:", f"{total_steps / max(elapsed, 1e-6):.1f}"),
    ]
    lines.append(_kv_table(rows))
    lines.append("")

    if final_metrics:
        lines.append("  Final metrics:")
        metric_rows = []
        for k, v in final_metrics.items():
            if isinstance(v, float):
                metric_rows.append((f"  {k}:", f"{v:.6f}"))
            else:
                metric_rows.append((f"  {k}:", str(v)))
        lines.append(_kv_table(metric_rows, indent=4))

    lines.append("")
    lines.append(f"  Output directory: {output_dir}")
    lines.append(_hrule(w, "-"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation table
# ---------------------------------------------------------------------------

def format_eval_table(
    results: dict[str, float],
    title: str = "Evaluation Results",
) -> str:
    """Format evaluation metrics as a clean table."""
    w = min(_term_width(), 76)
    lines = [_hrule(w, "-"), f" {title}", _hrule(w, "-")]
    rows = []
    for k, v in results.items():
        if isinstance(v, float):
            rows.append((k, f"{v:.6f}"))
        else:
            rows.append((k, str(v)))
    lines.append(_kv_table(rows))
    lines.append(_hrule(w, "-"))
    return "\n".join(lines)
