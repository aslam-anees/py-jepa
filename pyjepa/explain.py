"""Tensor-only diagnostics. Attention describes routing, not causal importance."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn import functional as F


@contextmanager
def evaluating(model):
    modes = {m: m.training for m in model.modules()}
    try:
        yield model.eval()
    finally:
        for module, mode in modes.items():
            module.training = mode


@torch.no_grad()
def patch_pca(tokens, grid):
    """Joint RGB projection for (batch, patches, features) image or video tokens."""
    x = tokens.detach().float().cpu().flatten(0, 1)
    x = x - x.mean(0)
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    rgb = x @ v[:3].T
    rgb = (rgb - rgb.amin(0)) / (rgb.amax(0) - rgb.amin(0)).clamp_min(1e-12)
    return F.pad(rgb, (0, 3 - rgb.size(-1))).reshape(len(tokens), *grid, 3)


@torch.no_grad()
def prediction_error(predictions, targets, indices, grid):
    """Average overlapping masked errors. NaN indicates an unobserved patch."""
    if torch.is_tensor(predictions):
        predictions, targets, indices = [predictions], [targets], [indices]
    out = predictions[0].new_zeros(len(predictions[0]), *grid).flatten(1)
    counts = torch.zeros_like(out)
    for p, t, i in zip(predictions, targets, indices):
        error = (p - t).square().mean(-1)
        out.scatter_add_(1, i, error)
        counts.scatter_add_(1, i, torch.ones_like(error))
    return (out / counts).reshape(len(out), *grid)


@torch.no_grad()
def patch_similarity(tokens, index):
    """Cosine similarity to the selected patch for every batch item."""
    return F.cosine_similarity(tokens, tokens[:, index, None, :], dim=-1)


@torch.no_grad()
def nearest_neighbors(queries, bank, k=5, chunk_size=512):
    """Return cosine scores and indices without a full query by bank matrix."""
    if min(len(queries), len(bank), k, chunk_size) < 1:
        raise ValueError("Provide nonempty inputs and positive k and chunk_size")
    normalized = F.normalize(bank).T
    hits = [(F.normalize(x) @ normalized).topk(min(k, len(bank))) for x in queries.split(chunk_size)]
    return tuple(torch.cat(rows) for rows in zip(*hits))


@torch.no_grad()
def attention_map(encoder, x, layer=-1):
    """Return per-head (B,heads,N,N) attention for one transformer block."""
    encoder = getattr(encoder, "backbone", encoder)
    with evaluating(encoder):
        return encoder.attention_map(x, layer)


@torch.no_grad()
def state_probe(train_x, train_y, test_x, test_y):
    """Fit a CPU linear readout with intercept and report held-out R²."""

    def design(x):
        return F.pad(x.detach().cpu().double(), (0, 1), value=1)

    y = test_y.detach().cpu().double()
    w = torch.linalg.lstsq(design(train_x), train_y.detach().cpu().double(), driver="gelsd").solution
    prediction = design(test_x) @ w
    total = (y - y.mean(0)).square().sum()
    if total == 0:
        raise ValueError("R² needs variation in held-out states")
    return {"r2": float(1 - (prediction - y).square().sum() / total), "predictions": prediction}


@torch.no_grad()
def surprise_timeline(model, info):
    from .inference import surprise_score

    with evaluating(model):
        return surprise_score(model, info, history_size=model.history_size)


@torch.no_grad()
def plan_costs(model, info, candidates):
    """Score (B,S,H,A) action candidates and return each environment's winner."""
    with evaluating(model):
        costs = model.get_cost(info, candidates)
    return {"costs": costs, "best_index": costs.argmin(1)}
