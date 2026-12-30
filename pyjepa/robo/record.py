"""Record simulator trajectories as ROS 2 images and command arrays."""

import numpy as np

from .graph import Graph


def record_rollout(path, pixels, actions, *, dt, namespace="/sim"):
    """Record T+1 HWC frames and T applied commands with simulated timestamps."""
    frames = np.asarray(pixels)
    commands = np.asarray(actions, dtype=np.float32)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not frames.size:
        raise ValueError("Expected uint8 [T+1, H, W, 3] RGB frames")
    if (
        commands.ndim != 2
        or not commands.size
        or len(commands) + 1 != len(frames)
        or not np.isfinite(commands).all()
    ):
        raise ValueError("Expected finite [T, A] applied commands and one additional final frame")
    if not 1e-9 <= dt < np.inf:
        raise ValueError("Expected a positive time step of at least one nanosecond")
    graph = Graph()
    node = graph.create_node("simulator", namespace=namespace)
    image_type = graph.message_type("sensor_msgs/msg/Image")
    header = graph.message_type("std_msgs/msg/Header")
    stamp = graph.message_type("builtin_interfaces/msg/Time")
    array = graph.message_type("std_msgs/msg/Float32MultiArray")
    layout = graph.message_type("std_msgs/msg/MultiArrayLayout")
    camera = node.create_publisher(image_type, "camera/image_raw", 1)
    control = node.create_publisher(array, "cmd", 1)
    h, w = frames.shape[1:3]
    with graph.record(path):
        for i, frame in enumerate(frames):
            # A zero command at the terminal observation records a stationary input boundary.
            action = commands[i] if i < len(commands) else np.zeros_like(commands[0])
            control.publish(array(layout([], 0), action.copy()))
            timestamp = stamp(*divmod(graph.time_ns, 10**9))
            camera.publish(image_type(header(timestamp, "camera"), h, w, "rgb8", 0, w * 3, frame.flatten()))
            graph.advance(dt)
