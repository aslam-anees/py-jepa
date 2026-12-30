"""Stream episode-local, action-aligned LeWM samples from robot logs."""

import numpy as np
import torch


def _frame(image, action, state, *, chw=False):
    image = torch.from_numpy(np.asarray(image).copy())
    if image.ndim != 3 or image.shape[0 if chw else -1] != 3:
        raise ValueError("Expected an RGB frame")
    if image.dtype != torch.uint8:
        if not image.is_floating_point() or not ((image >= 0) & (image <= 1)).all():
            raise ValueError("Use uint8 or float RGB in [0,1]")
        image = (image * 255).round().byte()
    row = {"pixels": image if chw else image.permute(2, 0, 1)}
    for name, value in (("action", action), ("state", state)):
        if value is not None:
            vector = torch.from_numpy(np.asarray(value, dtype=np.float32).copy()).flatten()
            if not vector.numel() or not vector.isfinite().all():
                raise ValueError(f"Invalid {name}")
            row[name] = vector
    if "action" not in row:
        raise ValueError("Missing action")
    return row


def _windows(rows, window, stride):
    if window < 2 or stride < 1:
        raise ValueError("Use window >= 2 and stride >= 1")
    frames = []
    previous = None
    for episode, index, frame in rows:
        if previous != (episode, index - 1):
            frames.clear()
            start = index
        previous = episode, index
        if index < start:
            continue
        frames.append(frame)
        if len(frames) == window:
            sample = {k: torch.stack([f[k] for f in frames]) for k in frames[0]}
            sample["action"][-1].zero_()
            sample["ep_idx"] = torch.full((window,), episode, dtype=torch.long)
            yield sample
            del frames[:stride]
            start += stride


def from_lerobot(dataset, *, window=7, stride=1, image="observation.image", state="observation.state"):
    """Iterate decoded LeRobot rows in recording order, with CHW images."""
    rows = (
        (
            int(r["episode_index"]),
            int(r["frame_index"]),
            _frame(r[image], r["action"], r[state] if state else None, chw=True),
        )
        for r in dataset
    )
    return _windows(rows, window, stride)


def from_rlds(episodes, *, window=7, stride=1, image="image", state=None, action="action"):
    """Read unbatched RLDS steps. Supply a callable for structured robot actions."""

    def rows():
        for episode, record in enumerate(episodes):
            for i, step in enumerate(record["steps"]):
                obs = step["observation"]
                u = action(step) if callable(action) else step[action]
                if bool(step.get("is_last", False)):
                    u = np.zeros_like(u)
                yield episode, i, _frame(obs[image], u, obs[state] if state else None)
                if bool(step.get("is_last", False)):
                    break

    return _windows(rows(), window, stride)


def from_rosbag(path, *, image, action, state=None, max_age=0.1, window=7, stride=1):
    """Read one ROS bag episode using recording timestamps and causal sample-and-hold.

    Topics: raw rgb8/bgr8 Image, Float32/64MultiArray commands, optional JointState.
    A stale command, stale joint sample or gap in images breaks the window.
    """
    from pathlib import Path

    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError('ROS bag import requires Python 3.10+ and "pyjepa[robo]"') from exc

    names = [image, action] + ([state] if state is not None else [])
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Supply distinct, nonempty ROS topic names")

    if not np.isfinite(max_age) or max_age <= 0:
        raise ValueError("max_age must be positive seconds")
    limit = round(max_age * 1e9)

    def rows():
        with AnyReader([Path(path)]) as reader:
            topics = {image: {"Image"}, action: {"Float32MultiArray", "Float64MultiArray"}}
            if state:
                topics[state] = {"JointState"}
            conns = [c for c in reader.connections if c.topic in topics]
            if {c.topic for c in conns} != topics.keys() or any(
                c.msgtype.split("/")[-1] not in topics[c.topic] for c in conns
            ):
                raise ValueError("Missing topic or incompatible ROS message type")
            latest = {}
            last = joints = None
            index = 0
            for conn, stamp, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                if conn.topic != image:
                    if conn.topic == state:
                        if joints is not None and joints != msg.name:
                            raise ValueError("Joint order changed")
                        joints = msg.name
                    latest[conn.topic] = stamp, msg.position if conn.topic == state else msg.data
                    continue
                index += 1
                if any(k not in latest or stamp - latest[k][0] > limit for k in topics if k != image):
                    continue
                if last is not None and not 0 < stamp - last <= limit:
                    index += 1
                last = stamp
                if msg.encoding not in ("rgb8", "bgr8") or msg.step < msg.width * 3:
                    raise ValueError("Expected rgb8 or bgr8 with a valid row stride")
                pixels = msg.data.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(
                    msg.height, msg.width, 3
                )
                if msg.encoding == "bgr8":
                    pixels = pixels[..., ::-1]
                yield 0, index, _frame(pixels, latest[action][1], latest[state][1] if state else None)

    return _windows(rows(), window, stride)
