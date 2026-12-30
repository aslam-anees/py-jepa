"""Local MuJoCo models and numerical task-space control."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class IKResult:
    qpos: np.ndarray
    error: float
    converged: bool


class Robot:
    """Use trusted local MJCF, URDF or version-compatible MJB files only."""

    def __init__(self, path, size=64, *, camera=-1, substeps=4, bounds=None):
        try:
            import mujoco as mj
        except ImportError as exc:
            raise ImportError('Install "pyjepa[robo]" to simulate MuJoCo models') from exc
        if not isinstance(substeps, int) or substeps < 1 or size < 1:
            raise ValueError("Expected positive size and integer substeps")
        self.mj = mj
        load = (
            mj.MjModel.from_binary_path if Path(path).suffix.lower() == ".mjb" else mj.MjModel.from_xml_path
        )
        self.model = m = load(str(path))
        self.data = mj.MjData(m)
        self.size, self.camera, self.substeps = size, camera, substeps
        self.renderer = None
        self.dt = m.opt.timestep * substeps
        self.action_dim = m.nu
        self.bounds = m.actuator_ctrlrange.copy()
        self.bounds[~m.actuator_ctrllimited.astype(bool)] = [-np.inf, np.inf]
        if bounds is not None:
            b = np.asarray(bounds, dtype=float)
            if (
                b.shape != (m.nu, 2)
                or not np.isfinite(b).all()
                or (b[:, 0] >= b[:, 1]).any()
                or (b[:, 0] < self.bounds[:, 0]).any()
                or (b[:, 1] > self.bounds[:, 1]).any()
            ):
                raise ValueError("Supply one finite [low, high] pair per actuator within model limits")
            self.bounds = b.copy()
        self.reset()

    @property
    def state(self):
        return np.concatenate((self.data.qpos, self.data.qvel))

    def reset(self, *, seed=None, options=None):
        self.mj.mj_resetData(self.model, self.data)
        if options:
            qpos = np.asarray(options["qpos"], dtype=float)
            if qpos.shape != (self.model.nq,) or not np.isfinite(qpos).all():
                raise ValueError("Expected a finite position for each qpos coordinate")
            self.data.qpos[:] = qpos
        self.mj.mj_forward(self.model, self.data)
        return self.state, {}

    def step(self, action):
        u = np.asarray(action, dtype=float)
        if not self.action_dim:
            raise ValueError("Model has no actuators. Add MJCF actuators before stepping.")
        if (
            u.shape != (self.action_dim,)
            or not np.isfinite(u).all()
            or (u < self.bounds[:, 0]).any()
            or (u > self.bounds[:, 1]).any()
        ):
            raise ValueError("Expected one finite in-range command per actuator")
        self.data.ctrl[:] = u
        self.mj.mj_step(self.model, self.data, nstep=self.substeps)
        self.mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.state).all() or any(w.number for w in self.data.warning):
            raise RuntimeError("MuJoCo reported a simulation warning. Check model and timestep.")
        return self.state, 0.0, False, False, {"time": self.data.time}

    def render(self):
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, height=self.size, width=self.size)
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def views(self, cameras, *, width=None, height=None):
        """Capture synchronized HWC RGB images at the current simulation time.

        Map observation keys to MuJoCo camera names or IDs. This is a snapshot
        API for independent observations. Use render() in single-camera loops.
        """
        if not cameras:
            raise ValueError("Select at least one camera")
        width = self.size if width is None else width
        height = self.size if height is None else height
        if min(width, height) < 1:
            raise ValueError("Expected positive camera dimensions")
        frames = {}
        renderer = self.mj.Renderer(self.model, height=height, width=width)
        try:
            for key, camera in cameras.items():
                renderer.update_scene(self.data, camera=camera)
                frames[key] = renderer.render().copy()
        finally:
            renderer.close()
        return frames

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def ik(self, site, target, *, iterations=100, tolerance=1e-4, damping=0.01):
        """Damped least-squares position IK for scalar joints. Leaves live state alone."""
        m, mj = self.model, self.mj
        goal = np.asarray(target, dtype=float)
        if (
            m.nq != m.njnt
            or goal.shape != (3,)
            or not np.isfinite(goal).all()
            or min(tolerance, iterations, damping) <= 0
        ):
            raise ValueError("Use hinge/slide joints, a finite XYZ goal and positive solver settings")
        d = mj.MjData(m)
        d.qpos[:] = self.data.qpos
        idx = m.site(site).id
        jac = np.empty((3, m.nv))
        limited = m.jnt_limited.astype(bool)
        best = None
        for i in range(iterations + 1):
            mj.mj_forward(m, d)
            delta = goal - d.site_xpos[idx]
            error = float(np.linalg.norm(delta))
            if best is None or error < best.error:
                best = IKResult(d.qpos.copy(), error, error <= tolerance)
            if best.converged or i == iterations:
                break
            mj.mj_jacSite(m, d, jac, None, idx)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(3), delta)
            d.qpos[:] += dq / max(1.0, np.linalg.norm(dq) / 0.25)
            d.qpos[limited] = np.clip(d.qpos[limited], *m.jnt_range[limited].T)
        return best

    def scan(self, origin, angles, *, max_range, exclude=-1):
        """Horizontal world-frame rays in radians. Misses return max_range."""
        p = np.asarray(origin, dtype=float)
        angles = np.asarray(angles, dtype=float)
        if (
            p.shape != (3,)
            or angles.ndim != 1
            or not np.isfinite(p).all()
            or not np.isfinite(angles).all()
            or not 0 < max_range < np.inf
        ):
            raise ValueError("Expected finite XYZ, angles and positive finite max_range")
        hit = np.empty(1, dtype=np.int32)
        distances = []
        for a in angles:
            ray = np.array([np.cos(a), np.sin(a), 0.0])
            distance = self.mj.mj_ray(self.model, self.data, p, ray, None, True, exclude, hit)
            distances.append(min(distance, max_range) if distance >= 0 else max_range)
        return np.array(distances)

    def _random(self, rng):
        if not np.isfinite(self.bounds).all():
            raise ValueError("Supply bounds for unlimited actuators")
        return rng.uniform(*self.bounds.T)

    def windows(self, episodes, steps, window, seed, count):
        import torch
        from torch.utils.data import default_collate

        from .episodes import _frame

        rng = np.random.default_rng(seed)
        clips = []
        for ep in range(episodes):
            self.reset()
            starts = rng.integers(steps - window + 2, size=count)
            indices = {t for start in starts for t in range(start, start + window)}
            frames = {}
            for t in range(steps + 1):
                u = self._random(rng)
                if t in indices:
                    frames[t] = _frame(self.render(), u, self.state)
                if t < steps:
                    self.step(u)
            for start in starts:
                clip = default_collate([frames[t] for t in range(start, start + window)])
                clip["action"][-1].zero_()
                clip["ep_idx"] = torch.full((window,), ep)
                clips.append(clip)
        return default_collate(clips)

    def evaluate(self, policy, episodes, steps, seed, artifacts, *, goal, tolerance=0.1):
        """Compare a state-feedback policy with uniform random controls."""
        from ..sim import Report

        goal = np.asarray(goal, dtype=float)
        if (
            goal.shape != self.state.shape
            or not np.isfinite(goal).all()
            or min(episodes, steps, tolerance) <= 0
        ):
            raise ValueError("Supply a finite full state goal and positive evaluation settings")
        rng = np.random.default_rng(seed)
        path = Path(artifacts)
        path.mkdir(parents=True, exist_ok=True)
        errors = np.empty((2, episodes))
        elapsed = 0.0
        for i in range(episodes):
            for j, name in enumerate(("policy", "random")):
                trace = [self.reset()[0]]
                commands = []
                if not j and hasattr(policy, "reset"):
                    policy.reset()
                for _ in range(steps):
                    if j:
                        action = self._random(rng)
                    else:
                        start = perf_counter()
                        action = policy(trace[-1].copy(), goal.copy())
                        elapsed += perf_counter() - start
                    trace.append(self.step(action)[0])
                    commands.append(np.copy(action))
                errors[j, i] = np.linalg.norm(trace[-1] - goal)
                np.savez(path / f"mujoco-{seed}-{i}-{name}.npz", state=trace, action=commands, goal=goal)
        success = (errors <= tolerance).mean(axis=1)
        return Report(
            success[0], errors[0].mean(), elapsed * 1000 / (episodes * steps), success[1], errors[1].mean()
        )
