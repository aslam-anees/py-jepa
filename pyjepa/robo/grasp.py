"""Frictional lift experiment with a freely moving block."""

from pathlib import Path

import numpy as np

from .physics import Robot


def grasp(force=3.0, *, friction=0.8, mass=0.1, render=False, retries=0, diagnostics=False):
    """Lift a block and optionally retry failed lifts in the same scene.

    Each retry opens the pads, returns to table height and increases the
    inward force by 1 N per jaw, up to 10 N. Attempt zero marks recovery.
    With diagnostics, record qpos and summed normal force (N) at each pad.
    """
    if type(retries) is not int or not 0 <= retries <= 5:
        raise ValueError("Use an integer retry count from 0 to 5")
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
        if retries:
            # Allow outward force during recovery on this model instance only.
            m.actuator_ctrlrange[1:, 0] = -1
            env.bounds[1:, 0] = -1
        records = []
        positions, forces = [], []
        cube = m.geom("cube").id
        pads = [m.geom(name).id for name in ("pad_l", "pad_r")]
        wrench = np.empty(6)

        def step(height, grip, attempt):
            env.step([height, grip, grip])
            d = env.data
            if diagnostics:
                positions.append(d.qpos.copy())
                normal = np.zeros(2)
                for index, contact in enumerate(d.contact):
                    pair = (contact.geom1, contact.geom2)
                    if cube in pair and contact.efc_address >= 0:
                        other = pair[1] if pair[0] == cube else pair[0]
                        if other in pads:
                            env.mj.mj_contactForce(m, d, index, wrench)
                            normal[pads.index(other)] += wrench[0]
                forces.append(normal)
            records.append(
                [
                    d.body("block").xpos[2],
                    d.body("lift").xpos[2],
                    d.ncon,
                    grip,
                    attempt,
                    d.joint("left").qpos[0] + d.joint("right").qpos[0],
                ]
            )

        for attempt in range(1, retries + 2):
            if attempt > 1:
                for t in np.arange(1, 201) * env.dt:
                    height = 0.15 * np.clip(1 - (t - 0.2) / 0.7, 0.0, 1.0)
                    step(height, -1.0 if t <= 0.2 else 0.0, 0)
            for t in np.arange(1, 301) * env.dt:
                height = 0.15 * np.clip((t - 0.4) / 0.7, 0.0, 1.0)
                step(height, force * min(1.0, t / 0.2), attempt)
            if records[-1][0] > 0.125 or force >= 10:
                break
            force = min(force + 1, 10)
        z, lift, contacts, grip, attempts, closure = np.array(records).T
        time = np.arange(1, len(records) + 1) * env.dt
        result = {
            "time": time,
            "height": z,
            "slip": lift - z,
            "contacts": contacts.astype(int),
            "lifted": bool(z[-1] > 0.125),
        }
        if retries:
            result.update(attempt=attempts.astype(int), force=grip, opening=0.094 - closure)
        if diagnostics:
            result.update(qpos=np.asarray(positions), pad_force=np.asarray(forces))
        if render:
            result["image"] = env.render()
        return result
    finally:
        env.close()
