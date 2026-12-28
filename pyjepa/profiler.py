"""Profiler — FLOPs, params, latency, and per-layer breakdown.

A unified profiler that combines:
* parameter / activation counting (zero deps),
* FLOPs estimation (via ``torch.utils.flop_counter`` if available),
* end-to-end latency measurement,
* per-layer timing using forward hooks.

Usage::

    report = pyjepa.profile(model, torch.randn(1, 3, 224, 224))
    print(report)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn

from .device.backend import get_device


@dataclass
class ProfileReport:
    total_params:      int
    trainable_params:  int
    flops:             Optional[int]
    latency_ms:        float
    latency_ms_std:    float
    throughput_samples_per_sec: float
    per_layer:         list[dict] = field(default_factory=list)
    device:            str = "cpu"
    batch_size:        int = 1

    def __str__(self) -> str:
        flop_str = f"{self.flops / 1e9:.2f} GFLOPs" if self.flops else "n/a"
        lines = [
            "",
            "─" * 60,
            "  Profile Report",
            "─" * 60,
            f"  Device       : {self.device}",
            f"  Batch size   : {self.batch_size}",
            f"  Params       : {self.total_params:,}  ({self.trainable_params:,} trainable)",
            f"  FLOPs        : {flop_str}",
            f"  Latency      : {self.latency_ms:.2f} ± {self.latency_ms_std:.2f} ms",
            f"  Throughput   : {self.throughput_samples_per_sec:.1f} samples/sec",
            "─" * 60,
        ]
        if self.per_layer:
            lines += ["  Top layers (by time):",
                      f"  {'Layer':<40} {'Params':>12} {'Time(ms)':>10}"]
            for r in self.per_layer[:10]:
                lines.append(
                    f"  {r['name'][:40]:<40} {r['params']:>12,} {r['time_ms']:>10.3f}"
                )
            lines.append("─" * 60)
        return "\n".join(lines)


def _count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _flops_count(model: nn.Module, example_input: torch.Tensor) -> Optional[int]:
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with FlopCounterMode(display=False) as counter:
            with torch.no_grad():
                model(example_input)
        return counter.get_total_flops()
    except Exception:
        return None


def _measure_latency(
    model: nn.Module,
    example_input: torch.Tensor,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(example_input)

    times = []
    sync = torch.cuda.synchronize if example_input.is_cuda else lambda: None
    with torch.no_grad():
        for _ in range(iters):
            sync()
            t0 = time.perf_counter()
            model(example_input)
            sync()
            times.append((time.perf_counter() - t0) * 1000)
    times_t = torch.tensor(times)
    return float(times_t.mean()), float(times_t.std())


def _per_layer_timing(
    model: nn.Module,
    example_input: torch.Tensor,
    top_n: int = 10,
) -> list[dict]:
    timings: dict[str, list[float]] = {}
    handles = []

    def make_hook(name: str):
        def hook(module, inp, out):
            sync = torch.cuda.synchronize if example_input.is_cuda else lambda: None
            sync()
            # We measure between hook entry / exit using a wrapper trick below.
            # The simpler approach: forward_pre_hook + forward_hook with timestamps.
        return hook

    starts: dict[str, float] = {}

    def pre_hook(name):
        def fn(module, inp):
            sync = torch.cuda.synchronize if example_input.is_cuda else lambda: None
            sync()
            starts[name] = time.perf_counter()
        return fn

    def post_hook(name):
        def fn(module, inp, out):
            sync = torch.cuda.synchronize if example_input.is_cuda else lambda: None
            sync()
            dt = (time.perf_counter() - starts[name]) * 1000
            timings.setdefault(name, []).append(dt)
        return fn

    leaf_modules = [(n, m) for n, m in model.named_modules() if not list(m.children())]
    for name, mod in leaf_modules:
        handles.append(mod.register_forward_pre_hook(pre_hook(name)))
        handles.append(mod.register_forward_hook(post_hook(name)))

    try:
        with torch.no_grad():
            model(example_input)
            model(example_input)
    finally:
        for h in handles:
            h.remove()

    rows = []
    for name, mod in leaf_modules:
        if name in timings:
            mean_t = sum(timings[name]) / len(timings[name])
            params = sum(p.numel() for p in mod.parameters())
            rows.append({"name": name, "params": params, "time_ms": mean_t})
    rows.sort(key=lambda r: r["time_ms"], reverse=True)
    return rows[:top_n]


def profile(
    model: nn.Module,
    example_input: torch.Tensor,
    *,
    device: Optional[str] = None,
    warmup: int = 5,
    iters: int = 20,
    per_layer: bool = True,
) -> ProfileReport:
    """Run a full profile: params, FLOPs, latency, top layers."""
    dev = get_device(device)
    model = model.to(dev).eval()
    example_input = example_input.to(dev)

    total, trainable = _count_params(model)
    flops = _flops_count(model, example_input)
    lat_mean, lat_std = _measure_latency(model, example_input, warmup=warmup, iters=iters)
    bs = example_input.shape[0] if example_input.ndim >= 1 else 1
    tput = bs / (lat_mean / 1000) if lat_mean > 0 else 0.0
    layers = _per_layer_timing(model, example_input) if per_layer else []

    return ProfileReport(
        total_params=total,
        trainable_params=trainable,
        flops=flops,
        latency_ms=lat_mean,
        latency_ms_std=lat_std,
        throughput_samples_per_sec=tput,
        per_layer=layers,
        device=str(dev),
        batch_size=bs,
    )
