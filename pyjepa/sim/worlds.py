"""Vectorized rooms and arm dynamics, state model and closed-loop control."""

import numpy as np

# 1. Worlds. NumPy only. step() takes batches: states (N, ns), actions (N, na)


class Rooms:
    """A mobile robot and two rooms joined by a doorway."""

    key, title, ns, na, shown, unit = "rooms", "Two rooms", 4, 2, 2, "m"
    dt, reach, detail = 0.1, 0.1, (4.0, 3.0, 0.5, 0.5, 0.3, 0.3)
    door, half, wall, edge = 0.25, 0.24, 0.1, 0.92

    def step(self, s, a):
        a = np.clip(a, -1, 1)
        p, v = s[:, :2], 0.8 * s[:, 2:] + 0.16 * a
        q = p + v * self.dt
        v = np.where(np.abs(q) > self.edge, 0, v)
        q = np.clip(q, -self.edge, self.edge)
        in_wall = np.abs(q[:, 0]) < self.wall
        blocked = in_wall & (np.abs(q[:, 1] - self.door) > self.half - 0.07)
        inside = np.abs(p[:, 0]) < self.wall
        front, jamb = blocked & ~inside, blocked & inside
        q[front, 0] = np.sign(p[front, 0]) * self.wall
        v[front, 0] = 0
        gap = self.door - q[:, 1]
        corner = front & (np.abs(gap) < self.half + 0.02)  # A round robot slides off the door frame.
        q[corner, 1] += np.sign(gap[corner]) * 0.03
        q[jamb, 1] = np.clip(q[jamb, 1], self.door - self.half + 0.07, self.door + self.half - 0.07)
        v[jamb, 1] = 0
        return np.concatenate([q, v], 1)

    def sample(self, rng, n):
        p = rng.uniform(-0.85, 0.85, (n, 2))
        p[:, 0] = np.where(np.abs(p[:, 0]) < 0.2, 0.4, p[:, 0])
        return np.concatenate([p, np.zeros((n, 2))], 1)

    def task(self, rng):
        s, g = self.sample(rng, 1), self.sample(rng, 1)
        s[0, 0], g[0, 0] = -abs(s[0, 0]), abs(g[0, 0])
        return s, g

    def distance(self, s, g):
        """Walking distance, through the doorway when the goal is in the other room."""
        p, q, d = s[:, :2], g[:, :2], np.array([[0.0, self.door]])
        direct = np.linalg.norm(p - q, axis=1)
        around = np.linalg.norm(p - d, axis=1) + np.linalg.norm(q - d, axis=1)
        return np.where(p[:, 0] * q[:, 0] < 0, around, direct)

    def points(self, s):
        return np.concatenate([s[:, :2], np.full((len(s), 1), 0.05)], 1)

    def push(self, s):
        return s + np.array([[0, 0, 0.9, -1.1]])

    def render(self, s, size):
        ax = np.linspace(-1, 1, size)
        x, y = np.meshgrid(ax, -ax)
        wall = (np.abs(x) < 0.06) & (np.abs(y - self.door) > self.half)
        d2 = (x - s[:, 0, None, None]) ** 2 + (y - s[:, 1, None, None]) ** 2
        blob = np.exp(-d2 / 0.02)[:, None]
        base = np.where(wall, 0.1, 0.96)[None, None]
        color = np.array([0.11, 0.25, 0.71])[None, :, None, None]
        return ((base * (1 - blob) + color * blob) * 255).astype(np.uint8)


class Arm:
    """Three joints: base yaw, shoulder, elbow. Actions are joint speeds."""

    key, title, ns, na, shown, unit = "arm", "Robot arm", 6, 3, 3, "m"
    dt, reach, detail = 0.1, 0.06, (0.4,) * 9
    z0, l1, l2 = 0.34, 0.5, 0.45
    low, high = np.array([-2.4, -0.3, 0.25]), np.array([2.4, 1.35, 2.3])

    def step(self, s, a):
        q, w = s[:, :3], s[:, 3:]
        pull = np.stack(
            [0 * q[:, 0], np.sin(q[:, 1]) + 0.4 * np.sin(q[:, 1] + q[:, 2]), 0.5 * np.sin(q[:, 1] + q[:, 2])],
            1,
        )
        w = w + 0.45 * (1.4 * np.clip(a, -1, 1) - w) + 0.07 * pull
        n = q + w * self.dt
        w = np.where((n < self.low) | (n > self.high), 0, w)
        return np.concatenate([np.clip(n, self.low, self.high), w], 1)

    def sample(self, rng, n):
        q = rng.uniform(self.low + 0.2, self.high - 0.2, (n, 3))
        return np.concatenate([q, np.zeros((n, 3))], 1)

    def task(self, rng):
        s, g = self.sample(rng, 1), self.sample(rng, 1)
        g[0, 0] = np.clip(s[0, 0] + rng.choice([-1, 1]) * rng.uniform(1.0, 1.8), -2.2, 2.2)
        return s, g

    def joints(self, s):
        a, b = s[:, 1], s[:, 1] + s[:, 2]
        r1, z1 = self.l1 * np.sin(a), self.z0 + self.l1 * np.cos(a)
        r2, z2 = r1 + self.l2 * np.sin(b), z1 + self.l2 * np.cos(b)
        c, k = np.cos(s[:, 0]), np.sin(s[:, 0])
        return np.stack([r1 * c, r1 * k, z1], 1), np.stack([r2 * c, r2 * k, z2], 1)

    def points(self, s):
        return self.joints(s)[1]

    def distance(self, s, g):
        return np.linalg.norm(self.points(s) - self.points(g), axis=1)

    def push(self, s):
        return s + np.array([[0, 0, 0, 2.6, -1.2, 0.8]])

    def render(self, s, size):
        """Three orthographic views, one per color channel."""
        elbow, tip = self.joints(s)
        base, top = np.zeros_like(tip), np.zeros_like(tip)
        top[:, 2] = self.z0
        ax = np.linspace(-1.05, 1.05, size)
        x, y = np.meshgrid(ax, -ax)
        out = np.empty((len(s), 3, size, size), np.float32)
        for c, (i, j, shift) in enumerate(((0, 2, 0.45), (1, 2, 0.45), (0, 1, 0.0))):
            near = np.full((len(s), size, size), 9.0, np.float32)
            for p, q in ((base, top), (top, elbow), (elbow, tip)):
                px, py = p[:, i, None, None], p[:, j, None, None] - shift
                dx, dy = q[:, i, None, None] - px, q[:, j, None, None] - shift - py
                t = np.clip(((x - px) * dx + (y - py) * dy) / (dx**2 + dy**2 + 1e-6), 0, 1)
                near = np.minimum(near, (x - px - t * dx) ** 2 + (y - py - t * dy) ** 2)
            out[:, c] = 0.96 - 0.86 * np.exp(-near / 0.006)
        return (out * 255).astype(np.uint8)


WORLDS = {w.key: w for w in (Rooms(), Arm())}


def random_actions(rng, n, steps, na):
    """Smooth exploration noise. Independent noise averages out and goes nowhere."""
    a, out = rng.uniform(-1, 1, (n, na)), []
    for _ in range(steps):
        a = np.clip(0.88 * a + 0.45 * rng.normal(size=(n, na)), -1, 1)
        out.append(a)
    return np.stack(out, 1)


def collect(world, episodes, steps, seed=0):
    rng = np.random.default_rng(seed)
    actions = random_actions(rng, episodes, steps, world.na)
    states = [world.sample(rng, episodes)]
    for t in range(steps):
        states.append(world.step(states[-1], actions[:, t]))
    return np.stack(states, 1), actions


def clips(world, count, steps, seed=0):
    """Short clips cut from long walks, so a model also sees the robot at full speed."""
    s, a = collect(world, count // 4 + 1, 40, seed)
    rng = np.random.default_rng(seed + 1)
    episode = rng.integers(0, len(s), count)[:, None]
    start = np.where(rng.random(count) < 0.2, 0, rng.integers(0, 41 - steps, count))[:, None]
    return s[episode, start + np.arange(steps + 1)], a[episode, start + np.arange(steps)]


class Dynamics:
    """Next-state regression on random Fourier features."""

    def __init__(self, world, samples=9000, features=512, seed=0):
        rng = np.random.default_rng(seed)
        ns, na = world.ns, world.na
        s, a = collect(world, samples // 40, 40, seed)
        self.low, self.high = s.min((0, 1)), s.max((0, 1))
        spread = [rng.uniform(self.low, self.high, (samples, ns)), rng.uniform(-1, 1, (samples, na))]
        if world.key == "rooms":
            solid = (np.abs(spread[0][:, 0]) < world.wall) & (
                np.abs(spread[0][:, 1] - world.door) > world.half - 0.07
            )
            spread = [v[~solid] for v in spread]
        x = np.concatenate(
            [np.concatenate([s[:, :-1], a], -1).reshape(-1, ns + na), np.concatenate(spread, 1)]
        )
        y = world.step(x[:, :ns], x[:, ns:]) - x[:, :ns]
        self.mean, self.std, self.scale = x.mean(0), x.std(0) + 1e-6, y.std(0) + 1e-6
        self.w = rng.normal(size=(ns + na, features)) * np.array(world.detail)[:, None]
        self.b = rng.uniform(0, 2 * np.pi, features)
        for name in ("mean", "std", "scale", "low", "high", "w", "b"):
            setattr(self, name, getattr(self, name).astype(np.float32))
        f = self._features(x.astype(np.float32)).astype(np.float64)
        self.coef = np.linalg.solve(f.T @ f + 1e-2 * np.eye(f.shape[1]), f.T @ (y / self.scale)).astype(
            np.float32
        )
        self.samples = len(x)

    def _features(self, x):
        z = (x - self.mean) / self.std
        return np.concatenate([np.cos(z @ self.w + self.b), z, np.ones((len(z), 1), np.float32)], 1)

    def step(self, s, a):
        x = np.concatenate([s, np.clip(a, -1, 1)], 1).astype(np.float32)
        return np.clip(s + self._features(x) @ self.coef * self.scale, self.low, self.high)


def roll(model, s, actions):
    """Predict all states for a batch of action sequences: (N, H, na) to (N, H, ns)."""
    if hasattr(model, "rollout"):
        return model.rollout(s, actions)
    z, out = np.repeat(s, len(actions), 0), []
    for t in range(actions.shape[1]):
        z = model.step(z, actions[:, t])
        out.append(z)
    return np.stack(out, 1)


def cem(world, model, s, goal, *, horizon=16, samples=160, iters=3, rng=None, init=None, keep=0):
    """Cross-entropy planning. Returns the plan and, if keep > 0, sample paths per iteration."""
    rng = rng or np.random.default_rng(0)
    mean = np.zeros((horizon, world.na)) if init is None else init
    std = np.full_like(mean, 0.8)
    best, best_cost, history = mean, np.inf, []
    g = np.repeat(goal, samples * horizon, 0)
    for _ in range(iters):
        a = np.clip(mean + std * rng.normal(size=(samples, *mean.shape)), -1, 1)
        a[0] = mean
        z = roll(model, s, a)
        far = world.distance(z.reshape(-1, world.ns), g).reshape(samples, horizon)
        cost = far.mean(1) + far[:, -1]
        elite = a[np.argsort(cost)[: max(8, samples // 10)]]
        mean, std = elite.mean(0), elite.std(0) + 0.05
        if cost.min() < best_cost:
            best, best_cost = a[cost.argmin()], float(cost.min())
        if keep:
            path = world.points(z[:keep].reshape(-1, world.ns)).reshape(-1, horizon, 3)
            history.append((path, cost[:keep], float(cost.min()), float(cost.mean())))
    return best, history


def control(world, model, s, goal, *, steps=60, replan=2, seed=0, policy="cem", timings=None, **options):
    """Closed loop: plan with the model, act in the real world. Returns states and actions."""
    rng = np.random.default_rng(seed)
    states, actions, plan = [s], [], None
    wander = random_actions(rng, 1, steps, world.na)[0]
    if hasattr(model, "observe"):
        model.observe(s)
    for t in range(steps):
        if policy == "random":
            a = wander[t]
        else:
            if t % replan == 0:
                init = (
                    None if plan is None else np.concatenate([plan[replan:], np.repeat(plan[-1:], replan, 0)])
                )
                from time import perf_counter

                start = perf_counter()
                plan, _ = cem(world, model, states[-1], goal, rng=rng, init=init, **options)
                if timings is not None:
                    timings.append(perf_counter() - start)
            a = plan[t % replan]
        states.append(world.step(states[-1], a[None]))
        actions.append(a)
        if hasattr(model, "observe"):
            model.observe(states[-1], a)
        if world.distance(states[-1], goal)[0] < world.reach * 0.6:
            break
    return np.concatenate(states), np.stack(actions)


def imagine(model, states, actions, length):
    """Open-loop predictions, restarted from the real state every `length` steps."""
    out = [states[0]]
    for t, a in enumerate(actions):
        start = states[t] if t % length == 0 else out[-1]
        out.append(model.step(start[None], a[None])[0])
    return np.stack(out)


def tensor(pixels):
    import torch

    return torch.from_numpy(np.ascontiguousarray(pixels)).float() / 255


class Latent:
    """A trained LeWM with the interface of Dynamics. A small readout turns embeddings into states."""

    def __init__(self, world, model, size, count=1000, ahead=6):
        import torch

        from pyjepa.models.lewm import unroll

        self.world, self.model, self.size, self.k = world, model, size, world.shown
        self.memory = h = model.history_size
        cut = count * 9 // 10
        training = clips(world, cut, h + ahead - 1, 11)
        validation = clips(world, count - cut, h + ahead - 1, 12)
        s, a = (np.concatenate(pair) for pair in zip(training, validation))
        z = self.encode(s.reshape(-1, world.ns)).reshape(count, h + ahead, -1)
        with torch.inference_mode():
            guess = torch.cat(
                [
                    unroll(model, b, model.action_encoder(c), h, ahead)
                    for b, c in zip(z[:, :h].split(256), torch.from_numpy(a).float().split(256))
                ]
            )
        # Embeddings lie on a curved surface, and predictions land slightly beside it. Fit on both.
        x = np.concatenate([z.numpy(), guess.numpy()], 1).astype(float)
        y = np.concatenate([s, s[:, h:]], 1)[..., : self.k]
        train = x[:cut].reshape(-1, x.shape[-1])
        self.mean = train.mean(0)
        spread, axes = np.linalg.eigh(np.cov(train.T))
        keep = spread > 0.01 * spread[-1]
        self.axes = axes[:, keep] / np.sqrt(spread[keep])
        rng = np.random.default_rng(0)
        self.f = rng.normal(size=(keep.sum(), 768)) * 0.4
        self.b = rng.uniform(0, 2 * np.pi, 768)
        f = self.lift(train)
        self.w = np.linalg.solve(f.T @ f + 0.3 * np.eye(f.shape[1]), f.T @ y[:cut].reshape(-1, self.k))
        real = y[cut:, : h + ahead].reshape(-1, self.k)
        miss = self.decode(x[cut:, : h + ahead])[..., : self.k].reshape(-1, self.k) - real
        self.r2 = float(1 - (miss**2).sum() / ((real - real.mean(0)) ** 2).sum())

    def lift(self, z):
        z = (z - self.mean) @ self.axes
        return np.concatenate([np.cos(z @ self.f + self.b), z, np.ones((*z.shape[:-1], 1))], -1)

    def encode(self, s):
        import torch

        with torch.inference_mode():
            x = tensor(self.world.render(s, self.size))
            return torch.cat([self.model.encode({"pixels": b})["emb"][:, 0] for b in x.split(256)])

    def decode(self, z):
        out = np.zeros((*z.shape[:-1], self.world.ns))
        out[..., : self.k] = self.lift(z) @ self.w
        return out

    def observe(self, s, action=None):
        z = self.encode(s)[0]
        if action is None:  # The robot starts at rest, so repeating the first frame is correct.
            self.z, self.a = [z] * self.memory, [np.zeros(self.world.na)] * (self.memory - 1)
        else:
            self.z = (self.z + [z])[-self.memory :]
            self.a = (self.a + [action])[-(self.memory - 1) :] if self.memory > 1 else []

    def rollout(self, s, actions):
        import torch

        with torch.inference_mode():
            context = {"context_emb": torch.stack(self.z)[None]}
            if self.memory > 1:
                context["past_actions"] = torch.from_numpy(np.stack(self.a)).float()[None]
            z = self.model.rollout_latent(context, torch.from_numpy(actions).float()[None])
            return self.decode(z[0, :, -actions.shape[1] :].numpy())
