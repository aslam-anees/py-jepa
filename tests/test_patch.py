import torch
from torch import nn
import pyjepa as pj

small = dict(encoder="vit_micro", img_size=32, patch_size=8, pred_depth=1)


def test_projector_defaults():
    m = pj.JEPA("lewm", action_dim=2, **small).model
    assert isinstance(m.projector.net[1], nn.BatchNorm1d)
    assert isinstance(m.pred_proj.net[1], nn.LayerNorm)
    assert pj.LeWMConfig().sigreg_weight == 0.09
    assert not pj.JEPA("lejepa", **small).model.projector[1].track_running_stats


def test_old_export(tmp_path):
    for kind, options in (
        ("lewm", dict(action_dim=2, projector_norm="layer")),
        ("lejepa", dict(projector_norm=None)),
    ):
        run = pj.JEPA(kind, **small, **options)
        run.config.pop("projector_norm")
        run.save(tmp_path / "old.pt")
        torch.testing.assert_close(
            run.model.state_dict(), pj.Experiment.load(tmp_path / "old.pt").model.state_dict()
        )


def test_refresh(tmp_path):
    run = pj.JEPA("lewm", action_dim=2, **small)
    data = dict(pixels=torch.rand(8, 4, 3, 32, 32), action=torch.rand(8, 4, 2))
    run.fit(data, device="cpu", output_dir=tmp_path, batch_size=4)
    bn = run.model.projector.net[1]
    assert bn.num_batches_tracked == 2 and bn.running_var.mean() < 0.5


def test_collapse_reason():
    z = torch.randn(64, 96)
    assert pj.embedding_stats(1 + 0.0002 * z)["reason"]
    assert pj.embedding_stats(0.05 * z, projected=True)["collapsed"]
    assert not pj.embedding_stats(z, projected=True)["collapsed"]


def test_blocks_fit():
    for frames in (1, 8):
        collate = pj.MultiBlock3DMaskCollator(
            [dict(num_blocks=4)], crop_size=224, num_frames=frames, patch_size=16, tubelet_size=1
        )
        for mask in collate(range(32))[2]:
            for block in mask:
                for axis in (block % 14, (block // 14) % 14):
                    assert axis.max() - axis.min() + 1 == len(axis.unique())


def test_short_history():
    from pyjepa.training.lewm import prediction_errors

    class M:
        def predict(self, z, a):
            return z + a

    z = torch.arange(4).view(1, 4, 1).float()
    a = torch.ones_like(z)
    a[:, 0] += 1
    assert prediction_errors(M(), z, a, 3, 1).mean() > 0


def test_history_error():
    from pyjepa.training.lewm import prediction_errors

    torch.manual_seed(1)

    class Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(2, 1)

        def predict(self, z, a):
            return self.w(torch.cat([z, a], -1))

    model = Linear()

    def samples():
        a = torch.randn(512, 4, 1)
        z = [torch.randn(512, 1)]
        for u in a[:, :3].unbind(1):
            z.append(0.7 * z[-1] + u + 0.1 * torch.randn_like(u))
        return torch.stack(z, 1), a

    opt = torch.optim.Adam(model.parameters(), lr=0.06)
    z, a = samples()
    for _ in range(150):
        opt.zero_grad()
        prediction_errors(model, z, a, 3, 1).mean().backward()
        opt.step()
    z, a = samples()
    e = prediction_errors(model, z, a, 3, 1).mean(0)
    print(e.detach().tolist())
    assert e[0] < 2 * e[2]


def test_peak(tmp_path):
    m = pj.JEPA("ijepa", **small)
    opt = torch.optim.AdamW(m.model.parameters(), lr=3e-5)
    values = []
    m.fit(
        torch.randn(6, 3, 32, 32),
        batch_size=2,
        optimizer=opt,
        on_step=lambda t, r: values.append(r["lr"]),
        output_dir=tmp_path,
        device="cpu",
    )
    assert max(values) == 3e-5
    trainer = pj.Trainer(m, lr=1e-5, epochs=200, device="cpu", output_dir=tmp_path / "small")
    engine = pj.IJEPATrainer(m.model, trainer.config, pj.IJEPAConfig(lr=1e-5))
    engine._schedule([0])
    assert max(engine.scheduler.step() for _ in range(200)) <= 1e-5


def test_uint8():
    m = pj.JEPA("lewm", action_dim=2, **small)
    pipe = pj.pipeline("world-model-rollout", m.model, device="cpu")
    x = torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8)
    a = torch.rand(2, 4, 2)
    y = pipe(x, a)
    assert y.shape[1] == 5
    torch.testing.assert_close(y, pipe(x.float() / 255, a))


def test_act():
    assert hasattr(pj.WorldModelPolicy, "act")


def test_monitor_short(tmp_path):
    import json

    class Custom(nn.Linear):
        def encode(self, x):
            return self(x)

        def training_step(self, x):
            return {"loss": self(x).square().mean() * 100}

    trainer = pj.Trainer(
        Custom(2, 64),
        epochs=1,
        device="cpu",
        output_dir=tmp_path,
        grad_clip=0.001,
        callbacks=[pj.CollapseMonitor()],
    )
    trainer.fit([torch.randn(64, 2)])
    rows = [json.loads(r) for r in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    health = {r["name"]: r["value"] for r in rows if r["step"] and r["split"] == "health"}
    assert health["low_rank"] and "std/median" in health and len(health) < 20


def test_baselines():
    run = pj.JEPA("temporal")
    assert "copy_last" in run.evaluate(torch.randn(8, 6, 1))


def test_default_blocks():
    m = pj.JEPA("ijepa", **small).model
    _, _, blocks = m.prepare_batch(torch.randn(8, 3, 32, 32))
    assert len(blocks) == 4


def test_fresh(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "metrics.jsonl").touch()
    pj.JEPA("temporal").fit(torch.rand(4, 6, 1), output_dir=d, device="cpu")
    assert (tmp_path / "run-2" / "metrics.jsonl").exists()


def test_monitor_config():
    cfg = pj.TrainConfig(monitor="val/loss", mode="max")
    trainer = type("Engine", (), dict(config=cfg))()
    pj.Checkpoint().configure(trainer)
    assert cfg.monitor == "val/loss" and cfg.mode == "max"


def test_sync():
    import inspect

    assert "finite.item()" not in inspect.getsource(pj.BaseTrainer.backward_step)


def test_ascii_logs(tmp_path):
    import os, subprocess, sys

    script = (
        'import pyjepa,torch; pyjepa.JEPA("temporal").fit(torch.randn(4,6,1), device="cpu",output_dir='
        + repr(str(tmp_path))
        + ")"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
    )
    assert b"UnicodeEncodeError" not in result.stderr


def test_defaults(tmp_path):
    import json

    pj.save_pretrained(pj.create_jepa("lewm", action_dim=2, **small), tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())["build"]
    assert config["history_size"] == 3 and config["emb_dim"] == 96


def test_stream():
    class Model(nn.Module):
        def get_cost(self, info, x):
            return x.square().mean((2, 3))

    cfg = pj.PlanConfig(action_dim=1, horizon=2, num_samples=5)
    policy = pj.WorldModelPolicy(Model(), pj.RandomShootingPlanner(cfg), cfg)
    first = policy({})
    assert not torch.equal(first, policy({}))
    policy.reset()
    torch.testing.assert_close(first, policy({}))


def test_dist_alias():
    assert pj.utils.AllReduce is pj.distributed.AllReduce


def test_public():
    assert len(pj.__all__) <= 24
    import pytest

    with pytest.warns(DeprecationWarning):
        assert pj.LinearProbeTrainer is pj.training.LinearProbeTrainer
