"""Calibrate a compact pen controller and compare on unseen paired poses."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from pyjepa.robo.pen import SpinPolicy, spin_trials


def benchmark(trials, seed, workers):
    rows = []

    def run(policy, phase, n, radius):
        result = spin_trials(policy, trials=n, radius=radius, seed=seed + (phase == "test"), workers=workers)
        valid = result["retained"]
        row = {
            "phase": phase,
            "radius": radius,
            "policy": asdict(policy),
            "trials": n,
            "successes": int(result["success"].sum()),
            "retained": int(valid.sum()),
            "unstable": int((~result["stable"]).sum()),
            "median_retained_turns": float(np.median(result["turns"][valid])) if valid.any() else None,
        }
        rows.append(row)
        print(row, flush=True)
        return row["successes"]

    candidates = [SpinPolicy(f) for f in (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8)]
    scores = [run(policy, "calibration", 128, 0.008) for policy in candidates]
    best = candidates[int(np.argmax(scores))]
    for radius in (0.008, 0.0088):
        for policy in (SpinPolicy(0.3), best, SpinPolicy(1.0), SpinPolicy(1.0, speed=0.0)):
            run(policy, "test", trials, radius)
    return {
        "task": "PyJEPA rotating parallel jaws",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "seed": seed,
        "test_seed": seed + 1,
        "selected": asdict(best),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("pen-results.json"))
    args = parser.parse_args()
    report = benchmark(args.trials, args.seed, args.workers)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
