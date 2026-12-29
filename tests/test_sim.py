import zipfile

import pytest
import torch

import pyjepa as pj


@pytest.mark.parametrize("name", ["rooms", "arm", "gym:Pendulum-v1", "gym:CartPole-v1"])
def test_collect(name):
    if name.startswith("gym"):
        pytest.importorskip("gymnasium")
        pytest.importorskip("pygame")
    env = pj.sim.make(name, size=32)
    try:
        data = pj.sim.collect(env, episodes=4, steps=10)
        assert data["pixels"].shape[1:] == (7, 3, 32, 32)
        assert data["action"].size(-1) == env.action_dim
        assert (data["ep_idx"] == data["ep_idx"][:, :1]).all()
        assert data["pixels"].float().std() > 0
        if not name.startswith("gym"):
            import numpy as np

            for t in range(6):
                state = env.world.step(data["state"][:, t].numpy(), data["action"][:, t].numpy())
                np.testing.assert_allclose(state, data["state"][:, t + 1], atol=1e-6)
    finally:
        env.close()


def test_control(tmp_path):
    env = pj.sim.make("rooms")
    report = pj.sim.evaluate(
        env,
        pj.sim.worlds.Dynamics(env.world),
        episodes=3,
        steps=40,
        horizon=10,
        samples=32,
        artifacts=tmp_path,
    )
    assert report.ms_per_plan > 0 and len(list(tmp_path.glob("*.npz"))) == 3
    assert report.final_distance < report.random_final_distance


def test_model_formats(tmp_path):
    run = pj.JEPA("lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2)
    data = pj.sim.collect(pj.sim.make("rooms", size=32), episodes=2)
    run.fit(data, device="cpu", output_dir=tmp_path / "run")
    run.save(tmp_path / "model.pt")
    pj.save_pretrained(run.model, tmp_path / "bundle")
    with zipfile.ZipFile(tmp_path / "model.zip", "w") as z:
        for path in (tmp_path / "bundle").iterdir():
            z.write(path, "bundle/" + path.name)
    run.model.eval()
    for name in ("model.pt", "model.zip", "bundle", "run", "run/checkpoints/best.pt"):
        net = pj.open(tmp_path / name)
        assert net.summary_info["action_dim"] == 2
        torch.testing.assert_close(net.encode(data["pixels"]), run.model.encode(data["pixels"]))


def test_safe(tmp_path):
    pytest.importorskip("safetensors")
    model = pj.JEPA("temporal").model
    pj.export.to_safetensors(model, tmp_path / "m.safetensors")
    torch.testing.assert_close(pj.open(tmp_path / "m.safetensors").state_dict(), model.state_dict())


def test_untrusted(tmp_path):
    marker = tmp_path / "marker"

    class Invalid:
        def __reduce__(self):
            return (eval, ("open(" + repr(str(marker)) + ",'w')",))

    torch.save(Invalid(), tmp_path / "a.pt")
    with pytest.raises(ValueError):
        pj.open(tmp_path / "a.pt")
    assert not marker.exists()
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("../model.pt", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        pj.open(tmp_path / "a.zip")
    torch.save({"layer": torch.zeros(1)}, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="encoder"):
        pj.open(tmp_path / "b.pt")
