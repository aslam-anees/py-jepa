"""Exercise actual ROS 2 discovery, transport, and subscription cleanup."""

import time

import pytest


def test_record(monkeypatch):
    import uuid

    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    rclpy = pytest.importorskip("rclpy")
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float32MultiArray

    from pyjepa.robo import ROSRecorder

    rclpy.init()
    node = rclpy.create_node("pyjepa_record_test", namespace=f"/pyjepa_test_{uuid.uuid4().hex}")
    try:
        rgb = node.create_publisher(Image, "camera", 10)
        cmd = node.create_publisher(Float32MultiArray, "command", 10)
        joint = node.create_publisher(JointState, "joint", 10)
        recorder = ROSRecorder(node, image="camera", action="command", state="joint", window=2, max_age=1.0)
        assert recorder.latest() is None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and recorder.latest() is None:
            cmd.publish(Float32MultiArray(data=[0.25]))
            joint.publish(JointState(name=["motor"], position=[0.5]))
            rgb.publish(Image(width=1, height=1, step=3, encoding="rgb8", data=[1, 2, 3]))
            for _ in range(4):
                rclpy.spin_once(node, timeout_sec=0.02)
        clip = recorder.latest()
        assert clip["action"].flatten().tolist() == [0.25, 0.0]
        assert clip["state"].flatten().tolist() == [0.5, 0.5]
        assert clip["pixels"][0, :, 0, 0].tolist() == [1, 2, 3]
        recorder.reset()
        assert recorder.latest() is None
        recorder.close()
        assert node.count_subscribers("command") == 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_bridge(monkeypatch):
    """Use a real rosbridge and local DDS publishers on unique test topics."""
    import os
    import uuid
    from concurrent.futures import ThreadPoolExecutor

    url = os.environ.get("PYJEPA_TEST_BRIDGE")
    if not url:
        pytest.skip("Start a local rosbridge and set PYJEPA_TEST_BRIDGE")
    import rclpy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float32MultiArray

    from pyjepa.robo import capture_ros

    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    prefix = f"/pj_{uuid.uuid4().hex}/"
    rclpy.init()
    node = rclpy.create_node("pj_bridge_test")
    try:
        rgb = node.create_publisher(Image, prefix + "camera", 10)
        cmd = node.create_publisher(Float32MultiArray, prefix + "cmd", 10)
        joint = node.create_publisher(JointState, prefix + "state", 10)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(
                capture_ros,
                url,
                image=prefix + "camera",
                action=prefix + "cmd",
                state=prefix + "state",
                window=3,
                max_age=1.0,
                timeout=15.0,
            )
            while not pending.done():
                cmd.publish(Float32MultiArray(data=[0.25]))
                joint.publish(JointState(name=["motor"], position=[0.5]))
                rgb.publish(Image(width=1, height=1, step=4, encoding="bgr8", data=[3, 2, 1, 0]))
                rclpy.spin_once(node, timeout_sec=0.04)
            clip = pending.result()
        assert clip["pixels"][:, :, 0, 0].tolist() == [[1, 2, 3]] * 3
        assert clip["action"].flatten().tolist() == [0.25, 0.25, 0.0]
        assert clip["state"].flatten().tolist() == [0.5] * 3
    finally:
        node.destroy_node()
        rclpy.shutdown()
