"""Render three synchronized views from a local MuJoCo Menagerie ALOHA scene."""

import argparse
from pathlib import Path

import numpy as np

from pyjepa import sim


def capture(scene):
    env = sim.make(f"mujoco:{scene}")
    try:
        mj, model, data = env.mj, env.model, env.data
        mj.mj_resetDataKeyframe(model, data, model.key("neutral_pose").id)
        mj.mj_forward(model, data)
        views = env.views(
            {
                "observation.images.cam_high": "teleoperator_pov",
                "observation.images.cam_left_wrist": "wrist_cam_left",
                "observation.images.cam_right_wrist": "wrist_cam_right",
            },
            width=640,
            height=360,
        )
        # Menagerie and FineART use different joint conventions. Keep names and
        # measured joint values together so consumers can explicitly map them.
        return {
            **views,
            "qpos": data.qpos.copy(),
            "joint_names": np.array([model.joint(i).name for i in range(model.njnt)]),
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, default=Path("aloha_views.npz"))
    args = parser.parse_args()
    np.savez_compressed(args.output, **capture(args.scene))
