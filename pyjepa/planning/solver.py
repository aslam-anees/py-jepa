"""Shared batched shooting loop. Sample and environment axes stay separate."""

from time import monotonic

import torch


@torch.no_grad()
def solve(cfg, model, info, initial, method, generator=None, deadline=None):
    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        return _search(cfg, model, info, initial, method, generator, deadline)
    finally:
        for m, mode in modes.items():
            m.training = mode


def _search(cfg, model, info, initial, method, generator=None, deadline=None):
    ref = next((v for v in info.values() if torch.is_tensor(v)), torch.zeros(1))
    device = next(model.parameters(), ref).device
    B, S, H, A = len(ref), cfg.num_samples, cfg.horizon, cfg.action_dim
    if min(S, H, A, cfg.num_iters, cfg.action_block) < 1:
        raise ValueError("Invalid sample count, action shape, bounds or iterations")
    lo, hi = cfg.bounds(device)
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in info.items()}
    if hasattr(model, "encode_context") and hasattr(model, "rollout_latent"):
        if "context_emb" not in data:
            data = model.encode_context(data)
    else:
        data = {
            k: v[:, None].expand(-1, S, *v.shape[1:]) if torch.is_tensor(v) else v for k, v in data.items()
        }
    random_device = device if device.type == "cuda" else torch.device("cpu")
    rng = generator or torch.Generator(device=random_device).manual_seed(cfg.seed)
    init = initial if initial is not None else cfg.init_mean
    mean = torch.zeros(B, H, A, device=device)
    if init is not None:
        mean.copy_(init)
    std = torch.full_like(mean, getattr(cfg, "noise_std", cfg.init_std))
    best_cost = mean.new_full((B,), float("inf"))
    best = mean.clone()
    for _ in range(1 if method == "random_shoot" else cfg.num_iters):
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        if method == "random_shoot":
            x = torch.rand(B, S, H, A, generator=rng, device=random_device).to(device)
            x = lo + x * (hi - lo)
        else:
            noise = torch.randn(B, S, H, A, generator=rng, device=random_device).to(device)
            x = (mean[:, None] + std[:, None] * noise).clamp(lo, hi)
        cost = model.get_cost(dict(data), x)
        if cost.shape != (B, S) or not torch.isfinite(cost).all():
            raise ValueError("Expected finite costs of shape (batch, samples)")
        if method == "mppi":
            weights = (-cost / max(cfg.temperature, 1e-6)).softmax(1)
            estimate = (weights[..., None, None] * x).sum(1)
            mean = mean.lerp(estimate, 1 - cfg.update_momentum)
            continue
        values, indices = cost.min(1)
        candidate = x[torch.arange(B, device=device), indices]
        best = torch.where((values < best_cost)[:, None, None], candidate, best)
        best_cost = torch.minimum(values, best_cost)
        if method == "cem":
            indices = cost.topk(min(S, max(1, cfg.num_elites)), largest=False).indices
            elite = x.gather(1, indices[..., None, None].expand(-1, -1, H, A))
            mean = mean.lerp(elite.mean(1), 1 - cfg.momentum)
            std = std.lerp(elite.std(1, unbiased=False).clamp_min(1e-4), 1 - cfg.momentum)
    result = mean if method == "mppi" or getattr(cfg, "return_mean", False) else best
    result = result.clamp(lo, hi)
    return result if B > 1 or cfg.keep_batch else result[0]
