import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import pyjepa as pj

VISION = dict(encoder="vit_micro", img_size=32, patch_size=8, pred_depth=1, pred_embed_dim=96)


def test_folder(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    for i in range(6):
        Image.new("RGB", (40, 50), (i * 20, 30, 100)).save(tmp_path / f"{i}.png")
    run = pj.JEPA("ijepa", **VISION)
    state = run.fit(
        tmp_path,
        device="cpu",
        batch_size=2,
        accumulate_steps=2,
        validation_data=tmp_path,
        output_dir=tmp_path / "run",
    )
    assert state.step == 2 and "val/loss" in state.extra["history"][0]
    assert run.evaluate(tmp_path)["loss"] > 0
    assert run.encode(tmp_path).shape == (6, 96)
    for name in (
        "config.yaml",
        "metrics.jsonl",
        "artifacts",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
        "env.json",
    ):
        assert (tmp_path / "run" / name).exists()
    rows = [json.loads(s) for s in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows} == {"train", "val"}
    assert all({"step", "name", "value"} <= r.keys() for r in rows)


@pytest.mark.parametrize("kind", ["ijepa", "vjepa", "lejepa", "temporal", "lewm"])
def test_contract(kind, tmp_path):
    options = VISION.copy()
    if kind == "vjepa":
        options["num_frames"] = 4
    if kind == "lewm":
        options.update(action_dim=2, emb_dim=64, history_size=2)
    run = pj.JEPA(kind, **options)
    x = torch.randn(4, 3, 32, 32)
    if kind == "vjepa":
        x = torch.randn(4, 3, 4, 32, 32)
    if kind == "temporal":
        x = torch.randn(4, 8, 1)
    if kind == "lejepa":
        x = torch.stack([x, x.flip(-1)], 1)
    if kind == "lewm":
        x = {"pixels": torch.randn(4, 4, 3, 32, 32), "action": torch.randn(4, 4, 2)}
    result = run.training_step(x)
    result.loss.backward()
    assert run.get_config()["kind"] == kind
    assert run.model.get_config()["name"] == kind
    state = pj.Trainer(run, device="cpu", output_dir=tmp_path, epochs=1).fit([x])
    assert state.step == 1


def test_hooks_and_custom(tmp_path):
    events = []

    class Watch(pj.Callback):
        def on_fit_start(self, t):
            events.append("start")

        def on_step_end(self, t, m):
            events.append(t.state.step)

        def on_validation_end(self, t, m):
            events.append("val")

        def on_epoch_end(self, t, m):
            events.append("epoch")

        def on_fit_end(self, t):
            events.append("end")

    @pj.register_jepa("linear_custom")
    class Linear(nn.Module):
        def __init__(self, width=4):
            super().__init__()
            self.encoder = nn.Linear(width, 2)

        def training_step(self, x):
            return {"loss": self.encoder(x).square().mean()}

    run = pj.JEPA("linear_custom", width=4)
    x = torch.rand(4, 4)
    data = DataLoader(x, batch_size=2)
    trainer = pj.Trainer(
        run,
        device="cpu",
        output_dir=tmp_path,
        epochs=5,
        callbacks=[Watch(), pj.EarlyStopping(patience=1, min_delta=100)],
    )
    assert trainer.fit(data, data).epoch == 2
    assert events == ["start", 1, 2, "val", "epoch", 3, 4, "val", "epoch", "end"]
    assert run.encode(x).shape == (4, 2)


def test_dataset(tmp_path):
    x = torch.rand(4, 3, 32, 32)
    data = TensorDataset(x, torch.arange(4))
    run = pj.Experiment("ijepa", **VISION)
    run.fit(data, device="cpu", output_dir=tmp_path)
    assert run.evaluate(DataLoader(data, batch_size=2))["loss"] > 0


def test_components():
    for name in ("loss", "mask", "planner", "environment"):
        register = getattr(pj, "register_" + name)
        create = getattr(pj, "create_" + name)

        @register("plus")
        def plus(value):
            return value + 1

        assert create("plus", value=2) == 3


def test_accumulation(tmp_path):
    x = torch.arange(16).view(8, 2).float()

    class Custom(nn.Linear):
        def training_step(self, batch):
            return {"loss": self(batch).square().mean()}

    def train(size, acc):
        torch.manual_seed(1)
        model = Custom(2, 1)
        trainer = pj.Trainer(
            model, device="cpu", epochs=1, output_dir=tmp_path / str(size), accumulate_steps=acc
        )
        trainer.fit(DataLoader(x, batch_size=size))
        return model.state_dict()

    torch.testing.assert_close(train(4, 1), train(2, 2))
