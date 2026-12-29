"""Compare controllers on identical goals and camera dropouts using a trained rooms export."""

import sys

import numpy as np
import torch

import pyjepa as pj
from pyjepa.estimate import LatentHistory, StateCost, fit_observer
from pyjepa.planning import CEMPlanner


def distance(x, g):
    door = x.new_tensor([0.0, 0.25])
    direct = (x[..., :2] - g[..., :2]).norm(dim=-1)
    around = (x[..., :2] - door).norm(dim=-1) + (g[..., :2] - door).norm(dim=-1)
    return torch.where(x[..., 0] * g[..., 0] < 0, around, direct)


def evaluate(model, env, observer, seed, filtered, batch=50, steps=60):
    w = env.world
    rng = np.random.default_rng(seed)
    starts, goals = zip(*(w.task(rng) for _ in range(batch)))
    x, g = np.concatenate(starts), np.concatenate(goals)
    visible = torch.as_tensor(rng.random((steps, batch)) >= 0.3)
    cfg = pj.PlanConfig(
        horizon=12, num_samples=64, num_elites=8, num_iters=3, seed=seed, keep_batch=True, max_variance=0.3
    )
    policy = pj.WorldModelPolicy(
        StateCost(observer.motion, distance), CEMPlanner(cfg), cfg, filter=observer if filtered else None
    )

    def camera():
        return torch.tensor(w.render(x, env.size))

    context = LatentHistory(model)
    z = context.advance(camera())
    position = observer.readout(z)
    velocity = torch.zeros_like(position)
    observer.reset(torch.cat([position, velocity], 1), torch.eye(4) * 0.005)
    measurement = None
    reached = np.zeros(batch, dtype=bool)
    for t in range(steps):
        info = dict(goal_state=torch.tensor(g, dtype=torch.float32), state=torch.cat([position, velocity], 1))
        if filtered and measurement is not None:
            info["measurement"] = measurement
        u = policy.act(info)[:, 0]
        x = w.step(x, u.numpy())
        reached |= w.distance(x, g) < w.reach
        if reached.all():
            break
        pixels = camera().float() / 255
        pixels[~visible[t]] = float("nan")
        z = context.advance(pixels, u, present=visible[t])
        current = observer.readout(z)
        velocity = (current - position) / w.dt
        position = current
        measurement = current.masked_fill(~visible[t, :, None], float("nan"))
    return int(reached.sum())


if __name__ == "__main__":
    torch.manual_seed(1)
    torch.set_num_threads(4)
    model = pj.open(sys.argv[1])
    env = pj.sim.make("rooms", size=32)
    observer = fit_observer(
        model,
        pj.sim.collect(env, episodes=250, seed=21),
        pj.sim.collect(env, episodes=50, seed=22),
        positions=2,
    )
    for seed in (17, 77, 137):
        print(seed, [evaluate(model, env, observer, seed, enabled) for enabled in (False, True)], flush=True)
