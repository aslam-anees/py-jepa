import json

import pytest
import torch

import pyjepa as pj
from pyjepa.cli import main


@pytest.mark.parametrize("kind", ["temporal", "lejepa"])
def test_regularized_training(kind, tmp_path):
    run = pj.Experiment(kind, img_size=32, patch_size=8, horizon=2, channels=3, num_proj=8)
    x = torch.randn(5, 8, 3) if kind == "temporal" else torch.randn(5, 2, 3, 32, 32)
    samples = x if kind == "temporal" else x[:, 0]
    before = run.predict(samples)
    seen = []
    state = run.fit(
        x,
        validation_data=x,
        device="cpu",
        output_dir=tmp_path,
        batch_size=2,
        on_step=lambda trainer, metrics: seen.append(trainer.state.step),
    )
    assert seen == [1, 2]
    assert state.best_loss == state.extra["history"][0]["val/loss"]
    assert 0 < state.best_loss < float("inf")
    assert not torch.equal(before, run.predict(samples))
    assert run.debug(samples)["finite"]
    assert run.model.training is False  # validation was last
    run.save(tmp_path / "export.pt")
    restored = pj.Experiment.load(tmp_path / "export.pt")
    torch.testing.assert_close(restored.predict(samples), run.predict(samples))
    if kind == "temporal":
        assert run.model.forecast(x[:, :-2]).shape == (5, 2, 64)
        assert run.predict(x[:, :3], pooling="none").shape == (5, 3, 64)


def test_resume_matches_continuous_training(tmp_path):
    x = torch.randn(6, 8, 1)

    def fit(directory, epochs, resume=False):
        torch.manual_seed(7)
        run = pj.Experiment("temporal", num_proj=8)
        state = run.fit(x, epochs=epochs, device="cpu", batch_size=3, output_dir=directory, resume=resume)
        return state, run.predict(x)

    fit(tmp_path, 1)
    state, actual = fit(tmp_path, 2, True)
    assert state.step == 4 and state.epoch == 2
    assert len(state.extra["history"]) == 2
    _, expected = fit(tmp_path / "control", 2)
    torch.testing.assert_close(actual, expected)
    assert fit(tmp_path, 2, True)[0].step == 4


def test_debug(capsys):
    assert main(["debug", "temporal", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["finite"] and report["effective_rank"] > 1
    assert pj.embedding_stats(torch.ones(5, 4))["collapsed"]
    assert not pj.embedding_stats(torch.tensor([[float("nan")]]))["finite"]


def test_invalid_loss_stops_before_step(tmp_path):
    run = pj.Experiment("temporal")
    before = [p.detach().clone() for p in run.model.parameters()]
    with pytest.raises(FloatingPointError, match="step 1"):
        run.fit(torch.full((3, 4, 1), float("nan")), output_dir=tmp_path, device="cpu")
    for p, q in zip(before, run.model.parameters()):
        torch.testing.assert_close(p, q)


@pytest.mark.parametrize("family", ["ijepa", "vjepa", "lewm"])
def test_hub(family, tmp_path):
    model = pj.from_pretrained(f"{family}-vit-tiny", img_size=32, patch_size=8, pred_depth=1)
    assert type(model).__name__.lower() == family
    model.save_pretrained(tmp_path)
    restored = pj.from_pretrained(tmp_path)
    torch.testing.assert_close(model.state_dict(), restored.state_dict())


def test_cli_training(tmp_path):
    torch.save(torch.randn(3, 8, 1), tmp_path / "series.pt")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  path: {tmp_path}/series.pt\ntraining:\n  device: cpu\n  output_dir: {tmp_path}\n"
    )
    assert main(["train", "temporal", "-c", str(config)]) == 0
    assert main(["debug", "--checkpoint", str(tmp_path / "experiment.pt")]) == 0


def test_pipelines():
    x = torch.randn(2, 3, 32, 32)
    run = pj.Experiment(img_size=32, patch_size=8)
    image = pj.pipeline("image-embedding", model=run.model, device="cpu")
    torch.testing.assert_close(image(x), run.predict(x))
    video = pj.Experiment("vjepa", img_size=32, patch_size=8, num_frames=4)
    clips = torch.randn(2, 4, 3, 32, 32)
    pipe = pj.pipeline("video-embedding", model=video.model, device="cpu")
    torch.testing.assert_close(pipe(clips), video.predict(clips.transpose(1, 2)))
    world = pj.create_jepa(
        "lewm", encoder="vit_tiny", img_size=32, patch_size=8, action_dim=2, pred_depth=1, emb_dim=64
    )
    rollout = pj.pipeline("world-model-rollout", model=world, device="cpu")
    assert rollout(x, torch.randn(2, 4, 2)).shape == (2, 5, 64)


def test_image_cli(tmp_path):
    image = pytest.importorskip("PIL.Image")
    for i in range(2):
        image.new("RGB", (32, 32), color=(i * 125, 64, 32)).save(tmp_path / f"{i}.png")
    config = tmp_path / "images.yaml"
    config.write_text(f"""model:
  type: ijepa
  encoder: vit_tiny
  img_size: 32
  patch_size: 8
  pred_depth: 1
training:
  device: cpu
  batch_size: 2
  epochs: 1
  num_workers: 0
  output_dir: {tmp_path}
data:
  root: {tmp_path}
""")
    assert main(["train", "ijepa", "-c", str(config)]) == 0
    sd = torch.load(tmp_path / "ckpt-latest.pt", map_location="cpu", weights_only=True)
    assert sd["step"] == sd["scheduler"]["step"] == sd["momentum"]["step"] == 1
    assert sd["optimizer"]["state"]


def test_regularizers_single_patch():
    preds = [torch.randn(2, 1, 4, requires_grad=True)]
    for reg in (pj.VarianceRegularizer(), pj.SIGReg(num_proj=8)):
        loss = pj.JEPALoss(reg_coeff=0.1, regularizer=reg)(preds, preds)["loss"]
        assert loss.isfinite()
        loss.backward()


def test_custom_micro_diffusion(tmp_path):
    run = pj.Experiment(
        encoder="vit_micro",
        img_size=32,
        patch_size=8,
        encoder_kwargs={"in_chans": 1, "depth": 2, "mlp_ratio": 2},
        predictor_kwargs={"use_mask_tokens": False, "mlp_ratio": 2},
    )
    x = torch.randn(4, 1, 32, 32)
    state = run.fit(x, validation_data=x, device="cpu", output_dir=tmp_path)
    assert state.best_loss < float("inf")
    assert run.predict(x).shape == (4, 96)
    run.save(tmp_path / "experiment.pt")
    torch.testing.assert_close(pj.Experiment.load(tmp_path / "experiment.pt").predict(x), run.predict(x))


def test_export_roundtrip(tmp_path):
    model = pj.vit_micro(img_size=32, patch_size=8).eval()
    x = torch.randn(2, 3, 32, 32)
    if hasattr(torch.export, "save"):
        path = pj.export.to_pt2(model, tmp_path / "encoder.pt2", x)
        torch.testing.assert_close(torch.export.load(str(path)).module()(x), model(x))
    if hasattr(torch.jit, "trace"):
        path = pj.export.to_torchscript(model, tmp_path / "encoder.pt", example_input=x)
        torch.testing.assert_close(torch.jit.load(str(path))(x), model(x))
