"""Seeded sensors for the built-in worlds. Calibrate on separate trajectories."""

from functools import lru_cache

import torch

from ..estimate import EKF, fit_noise, smooth
from ..estimate.kalman import _limit
from .worlds import Dynamics, collect


@lru_cache(maxsize=2)
def _calibration(world):
    net = Dynamics(world)
    w, b, coef, avg, std, scale, low, high = [
        torch.tensor(getattr(net, k)) for k in ("w", "b", "coef", "mean", "std", "scale", "low", "high")
    ]

    def motion(x, u):
        z = (torch.cat([x, u]) - avg) / std
        features = torch.cat([(z @ w + b).cos(), z, z.new_ones(1)])
        return (x + (features @ coef) * scale).clamp(low, high)

    def sensor(x):
        return x[: world.shown]

    s, a = collect(world, 32, 40, 173091)
    x = torch.tensor(s, dtype=torch.float32)
    q, _ = fit_noise(
        motion,
        sensor,
        dict(state=x, action=torch.tensor(a, dtype=torch.float32), measurement=x[..., : world.shown]),
    )
    return motion, sensor, q


def observe(world, states, actions, *, noise=0.05, missing=0.0, bad=0.0, seed=0, offline=False):
    """Generate position measurements, then filter or smooth whole episodes."""
    if noise <= 0 or not 0 <= missing <= 1 or not 0 <= bad <= 1:
        raise ValueError("Use positive noise and probabilities in [0,1]")
    rng = torch.Generator().manual_seed(seed)
    z = torch.as_tensor(states[..., : world.shown], dtype=torch.float32)
    u = torch.as_tensor(actions, dtype=torch.float32)
    z = z + noise * torch.randn(z.shape, generator=rng)
    corrupt = torch.rand(z.shape[:2], generator=rng) < bad
    gaps = torch.rand(z.shape[:2], generator=rng) < missing
    corrupt[:, 0] = gaps[:, 0] = False
    z[corrupt] += torch.randn(z[corrupt].shape, generator=rng)
    z[gaps] = torch.nan
    motion, sensor, q = _calibration(world)
    kf = EKF(motion, sensor, q, torch.eye(world.shown) * noise**2)
    start = z.new_zeros(len(z), world.ns)
    start[:, : world.shown] = z[:, 0]
    kf.reset(start, torch.eye(world.ns) * noise**2)
    if offline:
        return dict(measurement=z, smoothed_state=smooth(kf, u, z)[0])
    means, covs, surprise = [], [], []
    for t, v in enumerate(z.unbind(1)):
        if t:
            kf.predict(u[:, t - 1])
            kf.update(v)
        means.append(kf.mean)
        covs.append(kf.cov)
        surprise.append(kf.surprise)
    return dict(
        measurement=z,
        estimate=torch.stack(means, 1),
        cov=torch.stack(covs, 1),
        surprise=torch.stack(surprise, 1),
        limit=_limit(world.shown),
    )
