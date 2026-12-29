import json
import warnings

import pytest
import torch

import pyjepa as pj
from pyjepa.cli import main


def test_monitor(tmp_path):
    x = torch.randn(64, 64)
    assert pj.embedding_stats(x * 1.0e-6 + 1)["collapsed"]
    assert pj.embedding_stats(x * 1.0e-6)["collapsed"]
    assert not pj.embedding_stats(x)["collapsed"]
    run = pj.JEPA("ijepa", img_size=32, patch_size=8, encoder="vit_micro")
    for collapsed in (False, True):
        images = torch.randn(8, 3, 32, 32)
        if collapsed:
            images.zero_()
        path = tmp_path / str(collapsed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run.fit(images, device="cpu", output_dir=path, callbacks=[pj.CollapseMonitor(every=1)])
        assert any("collapse" in str(w.message) for w in caught) == collapsed
        names = {json.loads(line)["name"] for line in (path / "metrics.jsonl").read_text().splitlines()}
        assert {"mean_std", "effective_rank", "mean_cosine", "target_distance", "grad/encoder"} <= names


def test_explain():
    from pyjepa import explain

    z = torch.randn(3, 16, 8)
    assert explain.patch_pca(z, (4, 4)).shape == (3, 4, 4, 3)
    assert explain.patch_similarity(z, 0).shape == (3, 16)
    mask = torch.tensor([[1, 2]] * 3)
    err = explain.prediction_error(z[:, :2], z[:, :2] + 1, mask, (4, 4))
    assert err[:, 0, 1].all() and err[:, 0, 0].isnan().all()
    assert explain.nearest_neighbors(z[0], z[0], k=20)[1].shape == (16, 16)
    enc = pj.vit_micro(img_size=32, patch_size=8)
    attn = explain.attention_map(enc, torch.randn(2, 3, 32, 32))
    torch.testing.assert_close(attn.sum(-1), torch.ones(2, 3, 16))
    assert enc.training
    y = z[0, :, :1] * 2
    assert explain.state_probe(z[0, :12], y[:12], z[0, 12:], y[12:])["r2"] > 0.99


def test_doctor(capsys):
    assert main(["doctor", "ijepa", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mask_coverage"] > 0 and out["parameter_bytes"] > 0 and len(out["losses"]) >= 2


def test_world_tools():
    from benchmarks.baselines import compare

    run = pj.JEPA(
        "lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2, pred_depth=1, emb_dim=64
    )
    data = dict(pixels=torch.randn(3, 5, 3, 32, 32), action=torch.zeros(3, 5, 2))
    assert pj.explain.surprise_timeline(run.model, data).shape == (3, 2)
    report = compare(run, data)
    assert report["shuffled_actions"] == report["model"] and report["warnings"]
    info = {
        "pixels": data["pixels"][:, :3],
        "goal": data["pixels"][:, 3:4],
        "past_actions": data["action"][:, :2],
    }
    assert pj.explain.plan_costs(run.model, info, torch.randn(3, 4, 1, 2))["costs"].shape == (3, 4)
    from pyjepa.doctor import doctor

    with pytest.raises(ValueError, match="episode"):
        doctor(run, {**data, "ep_idx": torch.arange(5).repeat(3, 1)})
