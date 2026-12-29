"""Compare held-out latent predictions with trivial controls. No extra dependencies."""

import argparse
import json
from pathlib import Path

import torch

from pyjepa import Experiment
from pyjepa.baselines import compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    batch = torch.load(args.data, map_location="cpu", weights_only=True)
    print(json.dumps(compare(Experiment.load(args.experiment), batch), indent=2))
