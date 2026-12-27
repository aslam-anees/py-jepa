import pytest
import torch

from pyjepa import Experiment


@pytest.mark.parametrize("kind,frames", [("ijepa", 1), ("vjepa", 4)])
def test_workflow(kind, frames, tmp_path):
    exp = Experiment(kind, img_size=32, patch_size=8, num_frames=frames)
    info = exp.summary()
    assert 0 < info["trainable"] <= info["parameters"]
    x = torch.randn(4, *info["input_shape"])
    state = exp.fit(x, batch_size=2, device="cpu", output_dir=str(tmp_path), amp_dtype="none")
    assert state.step == 2
    exp.model.train()
    y = exp.predict(x, batch_size=3, normalize=True)
    assert exp.model.encoder.training and not y.requires_grad
    torch.testing.assert_close(y.norm(dim=1), torch.ones(4))
    tokens = exp.predict(x, pooling="none")
    torch.testing.assert_close(exp.predict(x), tokens.mean(dim=1))


def test_guidance():
    with pytest.raises(ValueError, match="Did you mean 'vit_tiny'"):
        Experiment(encoder="vit_tniy")
    with pytest.raises(ValueError, match="num_frames"):
        Experiment("vjepa")
    exp = Experiment(img_size=32, patch_size=8)
    with pytest.raises(ValueError, match="channel-first"):
        exp.predict(torch.rand(2, 32, 32, 3))
    with pytest.raises(ValueError, match="mask_ratio"):
        exp.fit(torch.rand(2, 3, 32, 32), mask_ratio=1)


def test_export(tmp_path):
    path = tmp_path / "image.pt"
    exp = Experiment(img_size=32, patch_size=8)
    x = torch.randn(2, 3, 32, 32)
    exp.save(path)
    restored = Experiment.load(path)
    assert restored.summary() == exp.summary()
    torch.testing.assert_close(restored.predict(x), exp.predict(x))
