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
