"""Opt-in checkpoint tests. No network requests in default CI."""

import os
from pathlib import Path

import numpy as np
import pytest

from pyjepa.vla.pretrained import FineARTVLA, OpenVLA


def test_trust_boundary(tmp_path):
    for policy in [OpenVLA, FineARTVLA]:
        with pytest.raises(ValueError, match="trust_code"):
            policy(tmp_path)
    (tmp_path / "config.json").write_text('{"type":"other"}')
    with pytest.raises(ValueError, match="openvla"):
        OpenVLA(tmp_path, trust_code=True)


def snapshot(name):
    path = os.getenv(name)
    if not path:
        pytest.skip(f"Set {name} to a reviewed model directory")
    return Path(path)


def test_openvla_snapshot():
    from pyjepa.sim.worlds import Rooms

    path = snapshot("PYJEPA_OPENVLA")
    frame = Rooms().render(np.array([[-0.5, 0.1, 0.0, 0.0]]), 224)[0].transpose(1, 2, 0)
    model = OpenVLA(path, device=os.getenv("PYJEPA_VLA_DEVICE", "cpu"), trust_code=True)
    action = model.predict(frame, "move toward the blue dot")
    assert action.shape == (7,) and np.isfinite(action).all()


def test_fineart_snapshot():
    """Use synchronized ALOHA observations supplied alongside the checkpoint."""
    path = snapshot("PYJEPA_FINEART")
    sample = snapshot("PYJEPA_FINEART_SAMPLE")
    model = FineARTVLA(path, device=os.getenv("PYJEPA_VLA_DEVICE", "cpu"), trust_code=True)
    with np.load(sample, allow_pickle=False) as obs:
        frames = {key: obs[key] for key in model.cameras}
        chunk = model.predict(frames, str(obs["task"].item()), state=obs["observation.state"])
    assert chunk.shape == (50, 14) and np.isfinite(chunk).all()
