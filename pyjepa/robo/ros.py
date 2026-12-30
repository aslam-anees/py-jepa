"""Read-only ROS 2 observation windows for an application-owned node."""

from collections import deque
from threading import Lock
from time import monotonic_ns

import numpy as np
import torch
from torch.utils.data import default_collate

from .episodes import _frame, _rgb


class _Window:
    """Shared causal sample-and-hold buffer for native ROS and rosbridge."""

    def __init__(self, image, action, state, window, max_age, precision):
        topics = [image, action] + ([state] if state is not None else [])
        if not all(topics) or len(set(topics)) != len(topics):
            raise ValueError("Supply distinct nonempty topics")
        if not isinstance(window, int) or window < 2 or not 0 < max_age < np.inf or precision not in (32, 64):
            raise ValueError("Use window >= 2, positive finite max_age and precision 32 or 64")
        self._lock = Lock()
        self._age = round(max_age * 1e9)
        self._frames = deque(maxlen=window)
        self._need_state = state is not None
        self._episode = -1
        self.reset()

    def reset(self):
        with self._lock:
            self._episode += 1
            self._frames.clear()
            self._joints = self._action = self._state = None
            self._last = self._act_time = self._state_time = 0

    def _command(self, msg):
        with self._lock:
            self._action = msg.data
            self._act_time = monotonic_ns()

    def _joint(self, msg):
        with self._lock:
            if self._joints is not None and self._joints != msg.name:
                self._frames.clear()
                raise ValueError("Joint order changed")
            self._joints = msg.name
            self._state = msg.position
            self._state_time = monotonic_ns()

    def _image(self, msg):
        with self._lock:
            now = monotonic_ns()
            if now - self._last > self._age:
                self._frames.clear()
            if (
                self._action is None
                or now - self._act_time > self._age
                or (self._need_state and (self._state is None or now - self._state_time > self._age))
            ):
                self._frames.clear()
                return
            self._frames.append(_frame(_rgb(msg), self._action, self._state))
            self._last = now

    def latest(self):
        """Return an independent CPU clip, or None while incomplete or stale."""
        with self._lock:
            if len(self._frames) < self._frames.maxlen or monotonic_ns() - self._last > self._age:
                return None
            frames, episode = list(self._frames), self._episode
        clip = default_collate(frames)
        clip["action"][-1].zero_()
        clip["ep_idx"] = torch.full((len(frames),), episode)
        return clip


class ROSRecorder(_Window):
    """Subscribe with the node's default mutually exclusive callback group.

    Spin the node in your application. Call reset between episodes and close
    before destroying the node. Poll latest() for the newest complete window.
    """

    def __init__(self, node, *, image, action, state=None, window=7, max_age=0.1, precision=32):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float32MultiArray, Float64MultiArray

        super().__init__(image, action, state, window, max_age, precision)
        self._node = node
        self._subscriptions = []
        command = Float32MultiArray if precision == 32 else Float64MultiArray
        sources = [(command, action, self._command), (Image, image, self._image)]
        if state:
            sources.append((JointState, state, self._joint))
        try:
            for kind, topic, callback in sources:
                self._subscriptions.append(
                    node.create_subscription(kind, topic, callback, qos_profile_sensor_data)
                )
        except Exception:
            self.close()
            raise

    def close(self):
        while self._subscriptions:
            self._node.destroy_subscription(self._subscriptions.pop())
        self.reset()


def capture_ros(url, *, image, action, state=None, window=7, max_age=0.1, timeout=10.0, precision=32):
    """Read one aligned clip over rosbridge JSON, closing the socket on exit.

    Uses local receipt times. The remote bridge must already be running.
    """
    import base64
    import json
    from time import monotonic
    from types import SimpleNamespace

    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise ImportError('Install "pyjepa[robo]" for rosbridge capture') from exc

    if not 0 < timeout < np.inf:
        raise ValueError("timeout must be finite and positive")
    buffer = _Window(image, action, state, window, max_age, precision)
    topics = {image: "sensor_msgs/msg/Image", action: f"std_msgs/msg/Float{precision}MultiArray"}
    if state:
        topics[state] = "sensor_msgs/msg/JointState"
    deadline = monotonic() + timeout
    with connect(url, open_timeout=timeout, close_timeout=1, max_size=16 << 20, max_queue=8) as socket:
        for topic, kind in topics.items():
            socket.send(json.dumps({"op": "subscribe", "topic": topic, "type": kind, "queue_length": 1}))
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("No synchronized ROS window received")
            packet = json.loads(socket.recv(timeout=remaining))
            if packet.get("op") == "status" and packet.get("level") == "error":
                raise ValueError(packet.get("msg", "rosbridge subscription failed"))
            if packet.get("op") != "publish" or packet.get("topic") not in topics:
                continue
            topic = packet["topic"]
            msg = SimpleNamespace(**packet["msg"])
            if topic == action:
                buffer._command(msg)
            elif topic == state:
                buffer._joint(msg)
            else:
                if isinstance(msg.data, str):
                    msg.data = np.frombuffer(base64.b64decode(msg.data, validate=True), dtype=np.uint8)
                else:
                    msg.data = np.asarray(msg.data, dtype=np.uint8)
                buffer._image(msg)
                clip = buffer.latest()
                if clip is not None:
                    return clip
