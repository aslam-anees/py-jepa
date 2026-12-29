"""Small, device-independent representation checks."""

import torch


@torch.no_grad()
def embedding_stats(features: torch.Tensor, *, per_dimension=False, projected=False) -> dict:
    """Measure batch diversity in pooled embeddings. Rank is bounded by N - 1."""
    if features.ndim != 2 or min(features.shape) < 1:
        raise ValueError("Expected nonempty (samples, features) embeddings")
    x = features.detach().cpu().float()
    report = {"output_shape": tuple(x.shape), "finite": bool(torch.isfinite(x).all())}
    if not report["finite"] or len(x) < 2:
        return report
    centered = x - x.mean(0)
    singular = torch.linalg.svdvals(centered)
    mass = singular.sum()
    rank = 0.0
    if mass > 0:
        p = singular / mass
        rank = float(torch.exp(-torch.special.xlogy(p, p).sum()))
    std = x.std(0, unbiased=False)
    scale = x.square().mean().sqrt().clamp_min(1e-12)
    normalized = torch.nn.functional.normalize(x, dim=1)
    cosine = (normalized.sum(0).square().sum() - normalized.square().sum()) / (len(x) * (len(x) - 1))
    relative = float(std.square().mean().sqrt() / scale)
    reason = ""
    if projected and std.mean() < 0.1:
        reason = "Projected standard deviation below 0.1"
    elif relative < 0.01 or std.mean() < 1e-5:
        reason = "Very little variation across samples"
    elif cosine > 0.999:
        reason = "Samples point in almost the same direction"
    elif min(len(x) - 1, x.shape[1]) >= 8 and rank < 1.5:
        reason = "Only one effective dimension"
    report.update(
        mean_cosine=float(cosine),
        relative_std=relative,
        std=std.tolist(),
        mean_std=float(x.std(0, unbiased=False).mean()),
        effective_rank=rank,
        low_rank=rank < 0.1 * min(len(x) - 1, x.shape[1]),
        collapsed=bool(reason),
        reason=reason,
    )
    if not per_dimension:
        report.pop("std")
    return report
