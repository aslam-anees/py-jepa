"""Small, reproducible preflight checks on disposable model copies."""

from __future__ import annotations

import math
from copy import deepcopy

import torch

from .device import to_device
from .models import IJEPA, LeWM


def doctor(run, batch, *, steps=5, lr=0.001, epochs=1, batches=1, mask_ratio=0.6):
    """Check a real training batch or a synthetic example without updating run."""
    if min(steps, epochs, batches, lr) <= 0:
        raise ValueError("Steps, epochs, batches and lr must be positive")
    model = deepcopy(run.model)
    device = next(model.parameters()).device
    batch = to_device(batch, device)
    x = batch["pixels"] if isinstance(batch, dict) else batch
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite data")
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    report = dict(
        shape=list(x.shape),
        minimum=float(x.min()),
        maximum=float(x.max()),
        parameter_bytes=size,
        estimated_training_bytes=size + 3 * trainable + x.numel() * x.element_size(),
        peak_lr=lr,
        optimizer_steps=epochs * batches,
        warmup_cap=epochs * batches // 10,
        episode_boundaries="not applicable",
        losses=[],
    )
    if isinstance(model, LeWM):
        ids = batch.get("ep_idx", batch.get("episode_idx"))
        if ids is None:
            report["episode_boundaries"] = "unknown, supply ep_idx or episode_idx"
        elif (ids != ids[:, :1]).any():
            raise ValueError("Trajectory crosses an episode boundary")
        else:
            report["episode_boundaries"] = "ok"
        if not torch.isfinite(batch["action"][:, :-1]).all():
            raise ValueError("Non-finite transition actions")
    if isinstance(model, IJEPA):
        batch = model.prepare_batch(batch, mask_ratio)
        _, enc, pred = batch
        if any((a[:, :, None] == b[:, None, :]).any() for a, b in zip(enc, pred)):
            raise ValueError("Context and targets overlap")
        total = model.encoder.backbone.pos_embed.size(1)
        report["mask_coverage"] = float(torch.cat(pred, 1).unique().numel() / total)
        report["target_fraction"] = sum(float(t.unique().numel()) for t in torch.cat(pred, 1)) / (
            len(x) * total
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model.training_step(batch)
        loss = result["loss"]
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        report["losses"].append(float(loss.detach()))
    report["loss_decreased"] = report["losses"][-1] < report["losses"][0]
    return report


def command(args):
    import json

    from .device import get_device
    from .experiment import JEPA

    torch.manual_seed(42)
    options = dict(encoder="vit_micro", img_size=32, patch_size=8, pred_depth=1, pred_embed_dim=96)
    if args.kind == "vjepa":
        options.update(num_frames=4)
    if args.kind == "lewm":
        options.update(action_dim=2, emb_dim=64)
    run = JEPA.load(args.checkpoint) if args.checkpoint else JEPA(args.kind, **options)
    run.model.to(get_device(args.device))
    if args.data:
        batch = torch.load(args.data, map_location="cpu", weights_only=True)
        batch = {k: v[:8] for k, v in batch.items()} if isinstance(batch, dict) else batch[:8]
    elif run.kind == "lewm":
        n = run.model.history_size + 1
        batch = dict(pixels=torch.rand(4, n, *run.shape), action=torch.randn(4, n, run.config["action_dim"]))
    elif run.kind == "temporal":
        batch = torch.randn(4, run.model.horizon + 8, run.shape[1])
    elif run.kind == "lejepa":
        batch = torch.randn(4, 2, *run.shape)
    else:
        batch = torch.randn(4, *run.shape)
    result = doctor(run, batch, steps=args.steps, epochs=args.epochs, batches=args.batches, lr=args.lr)
    result.update(model=run.kind, source="file" if args.data else "synthetic")
    if args.json:
        print(json.dumps(result))
    else:
        print(f"PyJEPA doctor  /  {run.kind}  /  {result['source']}")
        for k, v in result.items():
            print(f"  {k.replace('_', ' '):<28} {v}")
    return 0
