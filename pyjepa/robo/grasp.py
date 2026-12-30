"""Frictional lift experiment with a freely moving block."""

from pathlib import Path

import numpy as np

from .physics import Robot


def grasp(force=3.0, *, friction=0.8, mass=0.1, render=False):
    """Measure lift and slip under constant inward force per jaw in newtons."""
    if not 0 <= force <= 10 or not 0.01 <= mass <= 1 or not 0.01 <= friction <= 2:
        raise ValueError("Use 0–10 N per jaw, 0.01–1 kg and friction 0.01–2")
    env = Robot(Path(__file__).with_name("gripper.xml"), size=256, camera="front", substeps=5)
    try:
        m = env.model
        for name in ("cube", "pad_l", "pad_r"):
            m.geom(name).friction[0] = friction
        body = m.body("block")
        body.inertia[:] *= mass / body.mass[0]
        body.mass[0] = mass
        env.mj.mj_setConst(m, env.data)
        env.reset()
        time = np.arange(1, 301) * env.dt
        records = []
        for t in time:
            height = 0.15 * np.clip((t - 0.4) / 0.7, 0.0, 1.0)
            grip = force * min(1.0, t / 0.2)
            env.step([height, grip, grip])
            d = env.data
            records.append([d.body("block").xpos[2], d.body("lift").xpos[2], d.ncon])
        z, lift, contacts = np.array(records).T
        result = {
            "time": time,
            "height": z,
            "slip": lift - z,
            "contacts": contacts.astype(int),
            "lifted": bool(z[-1] > 0.125),
        }
        if render:
            result["image"] = env.render()
        return result
    finally:
        env.close()
