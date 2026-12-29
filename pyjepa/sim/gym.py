"""Gymnasium RGB collection with aligned, episode-local windows."""

import numpy as np
import torch


class GymEnv:
    def __init__(self, name, size, num_envs=4, **kwargs):
        try:
            import gymnasium as gym
        except ImportError as error:
            raise ImportError('Install with pip install "pyjepa[sim]"') from error
        self.gym = gym
        self.size = size
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.n = num_envs
        self.factory = lambda: gym.make(name, render_mode="rgb_array", **kwargs)
        self.env = self.factory()
        space = self.env.action_space
        self.discrete = isinstance(space, gym.spaces.Discrete)
        if not self.discrete and not isinstance(space, gym.spaces.Box):
            self.env.close()
            raise ValueError("Expected Box or Discrete actions")
        self.action_dim = 1 if self.discrete else int(np.prod(space.shape))

    def __getattr__(self, key):
        return getattr(self.env, key)

    def windows(self, episodes, steps, window, seed, count):
        from PIL import Image

        gym = self.gym
        rng = np.random.default_rng(seed)
        n = min(episodes, self.n)
        env = gym.vector.SyncVectorEnv([self.factory] * n)
        space = env.single_action_space
        results = []
        try:
            for group in range(0, episodes, n):
                obs, _ = env.reset(seed=seed + group)
                env.action_space.seed(seed + group)
                streams = [[] for _ in range(n)]
                done = np.zeros(n, dtype=bool)
                actions = env.action_space.sample()
                for t in range(steps + 1):
                    frames = env.render()
                    for j, frame in enumerate(frames):
                        if done[j]:
                            continue
                        image = np.asarray(
                            Image.fromarray(frame).convert("RGB").resize((self.size, self.size))
                        )
                        state = getattr(env.envs[j].unwrapped, "state", None)
                        state = obs[j] if state is None else state
                        streams[j].append(
                            (image.transpose(2, 0, 1), np.ravel(actions[j]).copy(), np.ravel(state).copy())
                        )
                    if t == steps:
                        break
                    obs, _, end, cut, _ = env.step(actions)
                    done |= end | cut
                    if done.all():
                        break
                    fresh = env.action_space.sample()
                    actions = (
                        fresh
                        if self.discrete
                        else np.clip(0.8 * actions + 0.2 * fresh, space.low, space.high).astype(space.dtype)
                    )
                for j, stream in enumerate(streams[: episodes - group]):
                    if len(stream) < window:
                        continue
                    for start in rng.integers(len(stream) - window + 1, size=count):
                        pixels, action, state = map(np.stack, zip(*stream[start : start + window]))
                        action[-1] = 0
                        results.append((pixels, action, state, np.full(window, group + j)))
        finally:
            env.close()
        if not results:
            raise ValueError("No complete windows before termination. Reduce the horizon.")
        return {
            k: torch.as_tensor(np.stack(v), dtype=d)
            for k, v, d in zip(
                ("pixels", "action", "state", "ep_idx"),
                zip(*results),
                (torch.uint8, torch.float32, torch.float32, torch.long),
            )
        }
