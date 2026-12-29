from pathlib import Path

import pytest
import torch

from pyjepa import sim

pytest.importorskip("newton")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_newton(device, tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "pendulum.urdf"
    env = sim.make(f"newton:{path}", num_envs=3, size=64, device=device)
    u = torch.tensor([[1.0], [-1.0], [0.0]], device=device)
    start = env.render()
    for _ in range(60):
        x = env.step(u)[0]
    assert x[0, 0] > 0 > x[1, 0] and x[2, 0] == 0
    assert not torch.equal(start, env.render())
    data = sim.collect(env, episodes=5, steps=10, clips_per_episode=2)
    assert data["pixels"].shape == (10, 7, 3, 64, 64)
    assert all(v.device.type == device for v in data.values())
    assert data["ep_idx"].unique().numel() == 5
    report = sim.evaluate(
        env,
        lambda x, g: torch.zeros_like(u),
        planner="policy",
        episodes=5,
        steps=25,
        goal=[0, 0],
        artifacts=tmp_path,
    )
    assert report.final_distance == 0 < report.random_final_distance
    assert len(list(tmp_path.glob("*.pt"))) == 4
    env.close()
