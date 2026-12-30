"""Small, reproducible control experiments. Optional backends load on demand."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import worlds


class WorldEnv:
    """Gymnasium-style single-agent interface to the vectorized NumPy worlds."""

    def __init__(self, world, size=64, steps=60):
        self.world, self.size, self.steps = world, size, steps
        self.action_dim = world.na
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state, self.goal = self.world.task(self.rng)
        self.t = 0
        return self.state[0].copy(), {"goal": self.goal[0].copy()}

    def step(self, action):
        self.state = self.world.step(self.state, np.asarray(action).reshape(1, self.action_dim))
        self.t += 1
        d = float(self.world.distance(self.state, self.goal)[0])
        return self.state[0].copy(), -d, d < self.world.reach, self.t >= self.steps, {"distance": d}

    def render(self):
        return self.world.render(self.state, self.size)[0].transpose(1, 2, 0)

    def close(self):
        pass


def make(name, *, size=64, **options):
    if name.startswith("mujoco:"):
        from ..robo.physics import Robot

        return Robot(name[7:], size, **options)
    if name.startswith("newton:"):
        from .newton import NewtonEnv

        return NewtonEnv(name[7:], size, **options)
    if name.startswith("matlab:"):
        from .matlab import MatlabEnv

        return MatlabEnv(name[7:], **options)
    if name.startswith("gym:"):
        from .gym import GymEnv

        return GymEnv(name[4:], size, **options)
    if name not in worlds.WORLDS:
        raise ValueError("Choose rooms, arm, gym:<id>, mujoco:<file>, newton:<urdf> or matlab:<function>")
    return WorldEnv(worlds.WORLDS[name], size, **options)


def collect(
    env,
    episodes=200,
    policy="random",
    seed=0,
    *,
    steps=40,
    history_size=3,
    num_preds=4,
    clips_per_episode=4,
    smooth=False,
    measurement_std=0.05,
):
    """Sample aligned windows. The last action is padding. All ids are per frame."""
    window = history_size + num_preds
    if min(episodes, history_size, num_preds, clips_per_episode) < 1 or steps < window - 1:
        raise ValueError("Each episode must cover history_size + num_preds frames")
    if policy != "random":
        raise ValueError("Collection currently supports policy='random'")
    if smooth and not isinstance(env, WorldEnv):
        raise ValueError(
            "Automatic smoothing requires rooms or arm. Use estimate.smooth with a calibrated external filter."
        )
    if not isinstance(env, WorldEnv):
        return env.windows(episodes, steps, window, seed, clips_per_episode)
    s, a = worlds.collect(env.world, episodes, steps, seed)
    rng = np.random.default_rng(seed + 1)
    ids = np.repeat(np.arange(episodes), clips_per_episode)
    start = rng.integers(1, steps - window + 2, len(ids)) if steps >= window else np.zeros(len(ids), int)
    start[rng.random(len(ids)) < 0.2] = 0
    t = start[:, None] + np.arange(window)
    extra = {}
    if smooth:
        from .sensors import observe

        observations = observe(env.world, s, a, noise=measurement_std, seed=seed + 2, offline=True)
        extra = {k: v[ids[:, None], t] for k, v in observations.items()}
    state = s[ids[:, None], t]
    actions = a[ids[:, None], t[:, :-1]]
    flat = state.reshape(-1, env.world.ns)
    images = np.concatenate([env.world.render(flat[i : i + 128], env.size) for i in range(0, len(flat), 128)])
    return dict(
        **extra,
        pixels=torch.from_numpy(images).view(len(ids), window, 3, env.size, env.size),
        action=torch.nn.functional.pad(torch.tensor(actions, dtype=torch.float32), (0, 0, 0, 1)),
        state=torch.tensor(state, dtype=torch.float32),
        ep_idx=torch.tensor(ids)[:, None].expand(-1, window),
    )


@dataclass
class Report:
    success_rate: float
    final_distance: float
    ms_per_plan: float
    random_success_rate: float
    random_final_distance: float


def evaluate(
    env, model, planner="cem", episodes=50, seed=0, *, artifacts="artifacts", steps=60, replan=2, **options
):
    """Evaluate paired goals with CEM and smooth random control in rooms or arm."""
    if planner == "policy" and hasattr(env, "evaluate"):
        return env.evaluate(model, episodes, steps, seed, artifacts, **options)
    if (
        not 1 <= replan <= options.get("horizon", 16)
        or steps < 1
        or min(options.get("samples", 160), options.get("iters", 3)) < 1
    ):
        raise ValueError("Use positive steps, samples and iterations and 1 <= replan <= horizon")
    if not isinstance(env, WorldEnv) or planner != "cem" or episodes < 1:
        raise ValueError("Use CEM with rooms or arm and positive episodes")
    from copy import deepcopy

    world = env.world
    if not isinstance(model, (worlds.Dynamics, worlds.Latent)):
        net = getattr(model, "model", model)
        from ..models import LeWM

        if not isinstance(net, LeWM) or net.action_encoder.patch_embed.in_channels != world.na:
            raise ValueError("Use a LeWM matching the action dimension of this world")
        model = worlds.Latent(world, deepcopy(net).cpu().eval(), env.size)
    path = Path(artifacts)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    costs = {"cem": [], "random": []}
    times = []
    for i in range(episodes):
        s, g = world.task(rng)
        replay = {"goal": g}
        for method in costs:
            trajectory, actions = worlds.control(
                world,
                model if method == "cem" else None,
                s,
                g,
                steps=steps,
                replan=replan,
                seed=seed + i,
                policy=method,
                timings=times,
                **options,
            )
            costs[method].append(world.distance(trajectory[-1:], g)[0])
            replay[method + "_states"] = trajectory
            replay[method + "_actions"] = actions
        np.savez_compressed(path / f"episode-{seed}-{i}.npz", **replay)

    def score(name):
        return float(np.mean(np.array(costs[name]) < world.reach))

    return Report(
        score("cem"),
        float(np.mean(costs["cem"])),
        1000 * float(np.mean(times)),
        score("random"),
        float(np.mean(costs["random"])),
    )
