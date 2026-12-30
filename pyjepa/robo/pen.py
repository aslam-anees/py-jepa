"""Free-body pen lift and spin under contact, using a motorized two-jaw wrist."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SpinPolicy:
    """Open-loop command profile in newtons, radians/second and seconds."""

    force: float = 1.0
    speed: float = 18.0
    ramp: float = 0.25

    def controls(self, time):
        if not (0 <= self.force <= 5 and 0 <= self.speed <= 40 and 0.02 <= self.ramp <= 1):
            raise ValueError("Use 0–5 N, 0–40 rad/s and a 0.02–1 s ramp")
        pinch = self.force * np.clip(time / 0.1, 0, 1)
        lift = 0.1 * np.clip((time - 0.2) / 0.3, 0, 1)
        spin = self.speed * np.clip((time - 0.55) / self.ramp, 0, 1)
        return np.column_stack([lift, spin, pinch, pinch])


def _model(radius):
    import mujoco as mj

    if not 0.006 <= radius <= 0.011:
        raise ValueError("Use a radius from 6 to 11 mm")
    spec = mj.MjSpec.from_file(str(Path(__file__).with_name("pen.xml")))
    spec.geom("barrel").size[0] = radius
    spec.body("pen").pos[2] = radius
    return spec.compile()


def _measure(states):
    # World-space direction of the pen's local +Z axis from its free-joint quaternion.
    w, x, y, z = states[:, :, 4:8].transpose(2, 0, 1)
    dx, dy = 2 * (x * z + w * y), 2 * (y * z - w * x)
    phase = np.unwrap(np.arctan2(dy, dx), axis=1)
    turns = (phase - phase[:, :1]) / (2 * np.pi)
    held = (
        (states[:, :, 3] > 0.075)
        & (np.hypot(dx, dy) > 0.8)
        & (np.linalg.norm(states[:, :, 1:3], axis=2) < 0.045)
    )
    stable = np.isfinite(states).all(axis=(1, 2)) & (np.diff(states[:, :, 0], axis=1) > 0).all(axis=1)
    return turns, held, stable


def spin_trials(policy, *, trials=32, seed=0, radius=0.008, workers=1, trace=False):
    """Run paired 2 s trials. Success requires a retained lift and three net turns."""
    import mujoco as mj
    from mujoco.rollout import rollout

    if not isinstance(trials, int) or trials < 1 or type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("Use positive integer trials and 1–16 workers")
    model = _model(radius)
    rng = np.random.default_rng(seed)
    offsets = rng.uniform([-0.002, -0.012, -0.2], [0.002, 0.012, 0.2], size=(trials, 3))
    time = np.arange(1000) * model.opt.timestep
    spin_start = round(0.55 / model.opt.timestep) - 1  # first recorded state follows step one
    commands = policy.controls(time)
    data = [mj.MjData(model) for _ in range(workers)]
    initial = np.zeros(mj.mj_stateSize(model, mj.mjtState.mjSTATE_FULLPHYSICS))
    mj.mj_getState(model, data[0], initial, mj.mjtState.mjSTATE_FULLPHYSICS)
    results = []
    for first in range(0, trials, 64):
        batch = offsets[first : first + 64]
        x = np.tile(initial, (len(batch), 1))
        x[:, 1:3] = batch[:, :2]
        c, s = np.cos(batch[:, 2] / 2), np.sin(batch[:, 2] / 2)
        x[:, 4:8] = np.column_stack([c, -c, -s, s]) / np.sqrt(2)
        states, _ = rollout(model, data, x, commands[None])
        turns, held, stable = _measure(states)
        retained = held[:, spin_start:].all(axis=1) & stable
        net = turns[:, -1] - turns[:, spin_start]
        results.append(
            {"turns": net, "retained": retained, "stable": stable, "success": retained & (net >= 3)}
        )
        if trace and first == 0:
            sample = {
                "time": states[0, :, 0],
                "height": states[0, :, 3],
                "rotation": turns[0],
                "qpos": states[0, :, 1 : 1 + model.nq],
            }
    result = {name: np.concatenate([row[name] for row in results]) for name in results[0]}
    result["offsets"] = offsets
    if trace:
        result.update(sample)
    return result


def render_pen(qpos, *, radius=0.008):
    """Render one pose from a spin_trials trace."""
    import mujoco as mj

    model = _model(radius)
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    with mj.Renderer(model, height=320, width=400) as renderer:
        renderer.update_scene(data, camera="oblique")
        return renderer.render()


def dex5s_summary(report):
    """Recompute stable-trial statistics from Unitree evaluate.py JSON."""
    clips = report.get("clips") if isinstance(report, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ValueError("Expected a nonempty Dex5s clips list")
    trials = successes = unstable = 0
    rates = []
    survival = []
    for i, row in enumerate(clips):
        if not isinstance(row, dict) or not row.get("clip"):
            raise ValueError(f"Missing clip name at index {i}")
        n, k, u = (row.get(key) for key in ("trials", "successes", "unstable"))
        if not all(type(v) is int and v >= 0 for v in (n, k, u)) or not n or k > n:
            raise ValueError(f"Invalid stable trial counts at index {i}")
        rate, frac = row.get("success_rate"), row.get("survived_fraction")
        if not all(type(v) in (int, float) and 0 <= v <= 1 for v in (rate, frac)) or abs(rate - k / n) > 1e-8:
            raise ValueError(f"Invalid clip rates at index {i}")
        trials += n
        successes += k
        unstable += u
        rates.append(k / n)
        survival.append(frac)
    return {
        "trials": trials,
        "successes": successes,
        "unstable": unstable,
        "pooled_success_rate": successes / trials,
        "mean_success_rate": sum(rates) / len(rates),
        "mean_survived_fraction": sum(survival) / len(survival),
        "clips_above_half": sum(r >= 0.5 for r in rates),
    }
