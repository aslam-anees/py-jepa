"""Two CPU workers exercise DDP without requiring accelerators."""

import json

import pytest
import torch
import torch.distributed as dist

import pyjepa as pj


def _worker(rank, root):
    dist.init_process_group("gloo", init_method=(root / "sync").as_uri(), rank=rank, world_size=2)
    try:
        for kind in ("temporal", "ijepa"):
            torch.manual_seed(10 + rank)
            run = pj.JEPA(kind, encoder="vit_micro", img_size=32, patch_size=8, num_proj=8)
            x = torch.randn(16, 6, 1) if kind == "temporal" else torch.randn(16, 3, 32, 32)
            state = run.fit(
                x, batch_size=2, accumulate_steps=2, device="cpu", output_dir=root / kind, validation_data=x
            )
            assert state.step == 2
            flat = torch.cat([p.detach().flatten() for p in run.model.parameters()])
            other = flat.clone()
            dist.broadcast(other, 0)
            torch.testing.assert_close(flat, other)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_distributed(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2, join=True)
    for kind in ("temporal", "ijepa"):
        rows = [json.loads(s) for s in (tmp_path / kind / "metrics.jsonl").read_text().splitlines()]
        assert sum(r["name"] == "loss" for r in rows) == 2
