"""Compare held-out latent predictions with trivial controls. No extra dependencies."""

import argparse
import json
from pathlib import Path

import torch

from pyjepa import Experiment
from pyjepa.explain import evaluating
from pyjepa.models.lewm import unroll


@torch.no_grad()
def compare(run, batch):
    model = run.model
    with evaluating(model):
        if run.kind == "lewm":
            out = model.encode(dict(batch))
            n = model.history_size
            history = out["emb"][:, :n]
            target = out["emb"][:, n:]
            actions = out["act_emb"]
            pred = unroll(model, history, actions, n, target.size(1))
            shuffled = unroll(model, history, actions.roll(1, 0), n, target.size(1))
        elif run.kind == "temporal":
            n = model.horizon
            history = model.target(batch[:, :-n])
            target = model.target(batch[:, -n:])
            pred = model.forecast(batch[:, :-n])
        else:
            raise ValueError("Last-state baselines require temporal or lewm")
        if len(target) < 2:
            raise ValueError("Use at least two independent windows")

        def error(y):
            return float((y - target).square().mean())

        report = dict(
            model=error(pred), copy_last=error(history[:, -1:]), mean=error(history.mean(1, keepdim=True))
        )
        report["beats_both"] = report["model"] < min(report["mean"], report["copy_last"])
        report["warnings"] = [] if report["beats_both"] else ["Prediction did not beat both simple baselines"]
        if run.kind == "lewm":
            report["shuffled_actions"] = error(shuffled)
            if report["shuffled_actions"] <= report["model"] * 1.01 + 1e-12:
                report["warnings"].append(
                    "Shuffling actions barely hurt or improved error. Check action alignment and diversity."
                )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    batch = torch.load(args.data, map_location="cpu", weights_only=True)
    print(json.dumps(compare(Experiment.load(args.experiment), batch), indent=2))
