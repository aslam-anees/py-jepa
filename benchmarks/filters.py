"""Seeded state-estimation check on independent episodes from both worlds."""

import numpy as np
import torch

from pyjepa.estimate import EKF, fit_noise, smooth
from pyjepa.sim.worlds import WORLDS, Dynamics, collect


def measure(name, noise, case, episodes=30, seed=17):
    world = WORLDS[name]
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

    gen = torch.Generator().manual_seed(seed)

    def data(n, start):
        states, actions = collect(world, n, 100, start)
        s = torch.tensor(states, dtype=torch.float32)
        return (
            s,
            torch.tensor(actions, dtype=torch.float32),
            s[:, :, : world.shown] + noise * torch.randn(n, 101, world.shown, generator=gen),
        )

    x, u, z = data(60, seed + 1)
    Q, R = fit_noise(motion, sensor, dict(state=x, action=u, measurement=z))
    x, u, z = data(episodes, seed)
    if case == "gap":
        z[:, 40:55] = float("nan")
    if case == "outliers":
        mask = torch.rand(episodes, 101, generator=gen) < 0.05
        mask[:, 0] = False
        z[mask] += torch.randn(z[mask].shape, generator=gen)
    start = torch.zeros_like(x[:, 0])
    start[:, : world.shown] = z[:, 0]
    cov = torch.eye(world.ns) * noise**2
    k = EKF(motion, sensor, Q, R)
    k.reset(start, cov)
    filtered = []
    for t, v in enumerate(z.unbind(1)):
        if t:
            k.predict(u[:, t - 1])
        k.update(v)
        filtered.append(k.mean)
    smoothed, _ = smooth(k.reset(start, cov), u, z)

    def error(y):
        d = world.points(x.flatten(0, 1).numpy()) - world.points(y.flatten(0, 1).numpy())
        err = np.linalg.norm(d, axis=1).reshape(episodes, -1)
        if case == "gap":
            err = err[:, 40:55]
        return round(float(err.mean() * 100), 3)

    return error(torch.stack(filtered, 1)), error(smoothed)


if __name__ == "__main__":
    for key, sigma in (("rooms", 0.05), ("arm", 0.15)):
        for mode in ("clean", "gap", "outliers"):
            print(key, mode, measure(key, sigma, mode), flush=True)
