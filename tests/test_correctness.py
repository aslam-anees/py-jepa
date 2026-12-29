import pytest
import torch
from torch import nn

import pyjepa as pj


def test_block_coverage():
    torch.manual_seed(17)
    collate = pj.MultiBlockMaskCollator([dict(num_blocks=4)])
    counts = torch.zeros(196)
    visible = counts.clone()
    for _ in range(100):
        _, contexts, targets = collate([0] * 32)
        counts += torch.bincount(torch.cat(targets, 1).flatten(), minlength=196)
        visible += torch.bincount(contexts[0].flatten(), minlength=196)
    for freq in (counts, visible):
        top, bottom = freq.chunk(2)
        assert abs(top.sum() / bottom.sum() - 1) < 0.05
    assert len(targets) == len(contexts) == 4
    for c, t in zip(contexts, targets):
        assert not (c[:, :, None] == t[:, None, :]).any()


class LinearWorld(nn.Module):
    history_size = 3

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.calls = 0
        self.action_encoder = nn.Identity()

    def encode(self, batch):
        self.calls += 1
        return dict(emb=batch["pixels"] * self.weight)

    def predict(self, z, a):
        return z + a


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_multistep(k):
    from pyjepa.training.lewm import prediction_errors

    z = torch.arange(3 + k).float().view(1, -1, 1)
    assert prediction_errors(LinearWorld(), z, torch.ones_like(z), 3, k).max() == 0


@pytest.mark.parametrize("planner", [pj.CEMPlanner, pj.MPPIPlanner, pj.RandomShootingPlanner])
def test_plans(planner):
    model = LinearWorld()
    from pyjepa.models.lewm import LeWM

    for name in ("encode_context", "rollout_latent", "get_cost", "criterion"):
        setattr(model, name, getattr(LeWM, name).__get__(model))
    data = dict(
        pixels=torch.zeros(2, 3, 1),
        past_actions=torch.ones(2, 2, 1) * 0.3,
        goal=torch.tensor([0.8, -0.8]).view(2, 1, 1),
    )
    solver = planner(pj.PlanConfig(horizon=1, action_dim=1, num_samples=512, num_iters=6, temperature=0.01))
    plan = solver(model, data)
    assert model.calls == 2 and plan.shape == (2, 1, 1)
    torch.testing.assert_close(plan, data["goal"], atol=0.08, rtol=0)
    torch.testing.assert_close(plan, solver(model, data))


SMALL = dict(encoder="vit_micro", img_size=32, patch_size=8, pred_depth=1, pred_embed_dim=96)


def test_schedule_and_conflict(tmp_path):
    run = pj.Experiment(**SMALL)
    x = torch.randn(6, 3, 32, 32)
    loader = torch.utils.data.DataLoader(
        x, batch_size=2, collate_fn=pj.RandomPatchMaskCollator([{}], 32, patch_size=8)
    )
    cfg = pj.TrainConfig(epochs=3, device="cpu", output_dir=tmp_path)
    trainer = pj.IJEPATrainer(run.model, cfg, pj.IJEPAConfig())
    values = []
    trainer.on_step(lambda t, m: values.append((m["lr"], m["ema"])))
    trainer.fit(loader, loader)
    assert values[0][0] == pytest.approx(0.001) and values[-1][1] < 1
    assert all(a[0] >= b[0] for a, b in zip(values, values[1:]))
    assert (tmp_path / "ckpt-best.pt").exists()
    assert "val" in (tmp_path / "metrics.csv").read_text()
    state = pj.Experiment(**SMALL).fit(x, device="cpu", output_dir=tmp_path)
    assert state.extra["output_dir"] == str(tmp_path) + "-2"


def test_frameskip(tmp_path):
    import numpy as np

    h5py = pytest.importorskip("h5py")
    ep = dict(action=np.arange(16).reshape(8, 2), ep_idx=np.array([0] * 4 + [1] * 4))
    path = tmp_path / "ep.h5"
    with h5py.File(path, "w") as f:
        for key, v in ep.items():
            f[key] = v
    ds = pj.data.HDF5TrajectoryDataset(path, 2, frameskip=2, keys_to_cache=())
    assert len(ds) == 2
    assert ds[0]["action"].tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert pj.data.TrajectoryDataset([ep], 2, 2, action_mode="sum")[0]["action"].tolist() == [
        [2, 4],
        [10, 12],
    ]
    model = pj.create_jepa("lewm", action_dim=4, **SMALL).eval()
    x = torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8)
    torch.testing.assert_close(
        model.encode({"pixels": x})["emb"], model.encode({"pixels": x.float() / 255})["emb"]
    )


def test_options():
    with pytest.raises(TypeError, match="pred_depth"):
        pj.create_jepa("ijepa", pred_dpeth=9, **SMALL)
    with pytest.raises(TypeError, match="depth"):
        pj.vit_micro(dpeth=3)


@pytest.mark.parametrize("name", ["ijepa", "vjepa", "lejepa", "lewm", "temporal"])
def test_local_save(name, tmp_path):
    options = dict(SMALL)
    if name == "vjepa":
        options.update(num_frames=4)
    if name == "lewm":
        options.update(action_dim=2)
    if name == "temporal":
        options = dict(channels=2)
    m = pj.create_jepa(name, **options)
    pj.save_pretrained(m, tmp_path)
    restored = pj.from_pretrained(tmp_path)
    torch.testing.assert_close(m.state_dict(), restored.state_dict())


def test_pipeline_and_serve(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    model = pj.create_jepa("ijepa", **SMALL).train()
    image = Image.new("RGB", (50, 40))
    embed = pj.pipeline("image-embedding", model, device="cpu")
    assert embed(image).shape == (1, 96)
    assert model.encoder.training
    pj.save_pretrained(model, tmp_path, preprocessor={"size": 32, "normalize": True})
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from pyjepa.serve import build_app

    with TestClient(build_app(str(tmp_path), device="cpu", max_bytes=20000)) as client:
        assert client.post("/embed", json={"input": torch.zeros(3, 8, 8).tolist()}).status_code == 200
        assert client.post("/embed", content=b"x" * 20001).status_code == 413


def test_knn_and_eval(tmp_path):
    x = torch.eye(4)
    data = [(x, torch.arange(4))]
    assert pj.Evaluator(nn.Identity(), device="cpu").knn(data, data, k=20, chunk_size=2).value == 1
    from pyjepa.cli import main

    torch.save((x, torch.arange(4)), tmp_path / "data.pt")
    assert main(["evaluate", "--train", str(tmp_path / "data.pt"), "--val", str(tmp_path / "data.pt")]) == 0


def test_registered(tmp_path):
    @pj.register_jepa("tiny_test")
    def make(pred_depth, encoder_kwargs, **opts):
        return nn.Linear(encoder_kwargs["inputs"], pred_depth)

    exp = pj.Experiment("tiny_test", encoder_kwargs={"inputs": 2}, pred_depth=5)
    pj.save_pretrained(exp.model, tmp_path)
    assert pj.from_pretrained(tmp_path)(torch.ones(4, 2)).shape == (4, 5)


def test_modes_and_rectangles(tmp_path):
    model = pj.create_jepa("ijepa", **SMALL).train()
    assert not model.target_encoder.training
    assert model.encoder(torch.rand(2, 3, 32, 48)).shape == (2, 24, 96)
    enc = nn.Sequential(nn.BatchNorm1d(4), nn.Dropout())
    trainer = pj.LinearProbeTrainer(
        enc,
        pj.TrainConfig(output_dir=tmp_path, device="cpu"),
        pj.FinetuneConfig(num_classes=2, head="linear", freeze_encoder=True),
        embed_dim=4,
    )
    trainer.model.train()
    assert not enc.training


def test_exact_resume(tmp_path):
    x = torch.randn(6, 3, 32, 32)

    def fit(folder, epochs, resume=False):
        torch.manual_seed(42)
        run = pj.Experiment(**SMALL)
        cfg = pj.TrainConfig(epochs=epochs, schedule_epochs=4, device="cpu", output_dir=folder, resume=resume)
        loader = torch.utils.data.DataLoader(
            x, batch_size=3, shuffle=True, collate_fn=pj.MultiBlockMaskCollator([{"num_blocks": 2}], 32, 8)
        )
        trainer = pj.IJEPATrainer(run.model, cfg, pj.IJEPAConfig())
        trainer.fit(loader)
        return run.model.state_dict()

    fit(tmp_path, 2)
    torch.testing.assert_close(fit(tmp_path, 4, True), fit(tmp_path / "full", 4), rtol=0, atol=0)


def test_policy_warm_start_and_reset():
    from pyjepa.planning import PlanConfig, WorldModelPolicy

    seen = []

    def solve(model, info, action_init):
        seen.append(action_init)
        return torch.arange(8).reshape(2, 4, 1)

    policy = WorldModelPolicy(None, solve, PlanConfig(action_block=2))
    policy({})
    policy({})
    policy.reset()
    policy({})
    assert seen[0] is None and seen[2] is None
    assert seen[1].squeeze(-1).tolist() == [[2, 3, 3, 3], [6, 7, 7, 7]]


def test_direct_world_export_and_rollout(tmp_path):
    model = pj.build_lewm(
        pj.vit_micro(img_size=32, patch_size=8), action_dim=2, pred_depth=1, emb_dim=64
    ).eval()
    pj.save_pretrained(model, tmp_path)
    restored = pj.from_pretrained(tmp_path).eval()
    pixels = torch.rand(2, 3, 3, 32, 32)
    actions = torch.randn(2, 3, 2)
    full = pj.rollout_latent(model, dict(pixels=pixels), actions)
    split = pj.rollout_latent(restored, dict(pixels=pixels, past_actions=actions[:, :2]), actions[:, 2:])
    torch.testing.assert_close(full, split)
