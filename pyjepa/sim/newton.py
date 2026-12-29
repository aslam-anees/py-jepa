"""Fixed-base URDF vector environments. Warp owns physics, torch owns observations."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import torch


class NewtonEnv:
    """Torque control with joint observations [q, qd] and orthographic link diagrams."""

    def __init__(self, path, size, *, num_envs=1, device=None, dt=1 / 120, extent=1.5, steps=240):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        if min(num_envs, size, dt, extent, steps) <= 0:
            raise ValueError("Expected positive dimensions and timestep")
        try:
            import newton
            import warp as wp
        except ImportError as exc:
            raise ImportError('Install with pip install "pyjepa[nvidia]" on Python 3.11+') from exc
        self.num_envs, self.size, self.dt, self.steps = num_envs, size, dt, steps
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if str(self.device) == "cuda":
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.wp, self.newton = wp, newton
        robot = newton.ModelBuilder()
        robot.add_urdf(str(Path(path).resolve()), floating=False)
        builder = newton.ModelBuilder()
        builder.replicate(robot, copy_count=num_envs)
        self.model = m = builder.finalize(device=str(self.device))
        self.solver = newton.solvers.SolverFeatherstone(m)
        self.pipe = newton.CollisionPipeline(m)
        self.contacts = self.pipe.contacts()
        self.control = m.control()
        self.force = wp.to_torch(self.control.joint_f).view(num_envs, -1)
        self.action_dim = self.force.size(1)
        coords = torch.linspace(-extent, extent, size, device=self.device)
        y, x = torch.meshgrid(-coords, coords, indexing="ij")
        self.grid = torch.stack((x, y), -1)
        self.radius = extent * 3 / size
        self.reset()

    def _sync(self):
        # Warp and torch may use different CUDA streams.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _observe(self):
        self._sync()
        q, v = [
            self.wp.to_torch(a).reshape(self.num_envs, -1) for a in (self.state.joint_q, self.state.joint_qd)
        ]
        return torch.cat((q, v), -1)

    def reset(self, *, seed=None, options=None):
        m = self.model
        self.t = 0
        self.state, self.next = m.state(), m.state()
        self.newton.eval_fk(m, m.joint_q, m.joint_qd, self.state)
        return self._observe(), {}

    def step(self, action):
        if action.shape != self.force.shape:
            raise ValueError(f"Use torques shaped {tuple(self.force.shape)}")
        self.force.copy_(action)
        self._sync()
        self.state.clear_forces()
        self.pipe.collide(self.state, self.contacts)
        self.solver.step(self.state, self.next, self.control, self.contacts, self.dt)
        self.state, self.next = self.next, self.state
        self.t += 1
        state = self._observe()
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return state, -self.force.square().sum(-1) * self.dt, done, done | (self.t >= self.steps), {}

    def render(self):
        """BCHW uint8. Project body origins and centers of mass onto the XZ plane."""
        pose = self.wp.to_torch(self.state.body_q)
        v, w = pose[:, 3:6], pose[:, 6:]
        com = self.wp.to_torch(self.model.body_com)
        offset = com + 2 * torch.cross(v, torch.cross(v, com, dim=-1) + w * com, dim=-1)
        origins = pose[:, :3].reshape(self.num_envs, -1, 3)
        starts = (origins - origins[:, :1])[..., [0, 2]]
        vectors = offset.reshape_as(origins)[..., [0, 2]]
        # Bound temporary memory independently of the number of links.
        distance = self.grid.new_full((self.num_envs, self.size, self.size), float("inf"))
        for a, d in zip(starts.unbind(1), vectors.unbind(1)):
            point = self.grid - a[:, None, None]
            d = d[:, None, None]
            t = ((point * d).sum(-1) / d.square().sum(-1).clamp_min(1e-10)).clamp(0, 1)
            distance = torch.minimum(distance, (point - t[..., None] * d).square().sum(-1))
        color = distance.new_tensor([28, 63, 180])[:, None, None]
        return torch.where(distance[:, None] < self.radius**2, color, 246).byte()

    def _actions(self, rng):
        return 2 * torch.rand(self.force.shape, device=self.device, generator=rng) - 1

    def windows(self, episodes, steps, window, seed, clips):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        images, states, actions = [], [], []
        for i in range(0, episodes, self.num_envs):
            n = min(episodes - i, self.num_envs)
            state, _ = self.reset()
            starts = torch.randint(steps - window + 2, (n, clips), device=self.device, generator=rng)
            ids = starts[..., None] + torch.arange(window, device=self.device)
            rows = torch.arange(n, device=self.device)[:, None, None]
            frames, trace, controls = [], [], []
            for t in range(steps + 1):
                frames.append(self.render()[:n])
                trace.append(state[:n])
                if t < steps:
                    action = self._actions(rng)
                    controls.append(action[:n])
                    state = self.step(action)[0]
            images.append(torch.stack(frames, 1)[rows, ids])
            states.append(torch.stack(trace, 1)[rows, ids])
            actions.append(torch.stack(controls, 1)[rows, ids[..., :-1]])
        return dict(
            pixels=torch.cat(images).flatten(0, 1),
            state=torch.cat(states).flatten(0, 1),
            action=torch.nn.functional.pad(torch.cat(actions).flatten(0, 1), (0, 0, 0, 1)),
            ep_idx=torch.arange(episodes, device=self.device)
            .repeat_interleave(clips)[:, None]
            .expand(-1, window),
        )

    @torch.no_grad()
    def evaluate(self, policy, episodes, steps, seed, artifacts, *, goal, tolerance=0.1):
        """Evaluate feedback policy(state, target) and paired uniform torques."""
        from . import Report

        if min(episodes, steps, tolerance) <= 0:
            raise ValueError("Use positive episodes, steps and tolerance")
        target = torch.as_tensor(goal, device=self.device, dtype=torch.float32)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        path = Path(artifacts)
        path.mkdir(parents=True, exist_ok=True)
        errors = [[], []]
        elapsed = 0
        for i in range(0, episodes, self.num_envs):
            n = min(episodes - i, self.num_envs)
            for j in (0, 1):
                state, _ = self.reset()
                goals = target.expand_as(state)
                if not j and hasattr(policy, "reset"):
                    policy.reset()
                trace = [state[:n]]
                controls = []
                for _ in range(steps):
                    if j:
                        action = self._actions(rng)
                    else:
                        self._sync()
                        start = perf_counter()
                        action = policy(state, goals)
                        self._sync()
                        elapsed += perf_counter() - start
                    state = self.step(action)[0]
                    trace.append(state[:n])
                    controls.append(action[:n].clone())
                errors[j].append((state - goals)[:n].norm(dim=1))
                torch.save(
                    dict(state=torch.stack(trace, 1), action=torch.stack(controls, 1), goal=goals[:n]),
                    path / f"newton-{seed}-{i}-{'random' if j else 'policy'}.pt",
                )
        a, b = map(torch.cat, errors)
        return Report(
            float((a < tolerance).float().mean()),
            float(a.mean()),
            1000 * elapsed / (steps * len(errors[0])),
            float((b < tolerance).float().mean()),
            float(b.mean()),
        )

    def close(self):
        self._sync()
