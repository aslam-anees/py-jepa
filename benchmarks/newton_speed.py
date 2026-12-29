"""Measure physics throughput after warm-up. Run from the repository root."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from pyjepa import sim


def measure(device, count, steps=120):
    path = Path(__file__).resolve().parents[1] / "examples" / "pendulum.urdf"
    env = sim.make(f"newton:{path}", device=device, num_envs=count, size=32)
    try:
        u = torch.linspace(0.25, 1, count, device=device)[:, None]
        for _ in range(12):
            env.step(u)
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(steps):
            x = env.step(u)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        pixels = env.render()
        assert x.device.type == pixels.device.type == device
        assert x.isfinite().all() and (x[:, 0].abs() > 0).all()
        assert pixels.shape == (count, 3, 32, 32)
        print(
            f"{device}  {count:4d} environments  {count * steps / elapsed:,.0f} environment steps/s",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    device = parser.parse_args().device
    if device == "cuda":
        print(torch.cuda.get_device_name())
    for count in (1, 64, 1024):
        measure(device, count)
