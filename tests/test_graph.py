import numpy as np
import pytest

from pyjepa import robo
from pyjepa.sim.worlds import Rooms

pytest.importorskip("rosbags")


def test_sim_clock_and_queue():
    graph = robo.Graph()
    source = graph.create_node("sensor", namespace="robot")
    receiver = graph.create_node("display")
    msg = graph.message_type("std_msgs/msg/Int32")
    pub = source.create_publisher(msg, "sample", 1)
    data = []
    sub = receiver.create_subscription(msg, "/robot/sample", lambda m: data.append(m.data), 2)
    for value in range(3):
        pub.publish(msg(value))
    assert sub.dropped == 1
    source.create_timer(0.1, lambda: pub.publish(msg(graph.time_ns // 1000000)))
    graph.advance(0.3)
    assert data == [1, 2, 100, 200, 300]
    assert graph.get_topic_names_and_types() == [("/robot/sample", ["std_msgs/msg/Int32"])]
    with pytest.raises(TypeError):
        pub.publish(graph.message_type("std_msgs/msg/String")("wrong"))
    receiver.create_subscription(msg, "/robot/sample", pub.publish, 1)
    with pytest.raises(RuntimeError, match="budget"):
        graph.advance(0.1, max_callbacks=12)


def test_sim_to_rosbag(tmp_path):
    world = Rooms()
    states = [np.array([[-0.4, 0.2, 0.0, 0.0]])]
    commands = np.array([[0.1, 0.2], [-0.2, 0.1], [0.5, 0.5]], np.float32)
    for action in commands:
        states.append(world.step(states[-1], action[None]))
    frames = world.render(np.vstack(states), 32).transpose(0, 2, 3, 1)
    bag = tmp_path / "trial"
    robo.record_rollout(bag, frames, commands, dt=world.dt)
    (clip,) = robo.from_rosbag(bag, image="/sim/camera/image_raw", action="/sim/cmd", window=4)
    np.testing.assert_array_equal(clip["pixels"].numpy(), frames.transpose(0, 3, 1, 2))
    np.testing.assert_array_equal(clip["action"][:-1], commands)
    assert not clip["action"][-1].any()


def test_synchronized_views():
    pytest.importorskip("mujoco")
    from pyjepa import sim

    env = sim.make(f"mujoco:{robo.REACHER}", camera="top", size=64)
    try:
        env.step([1.0, 0.5])
        before = env.state.copy()
        stamp = env.data.time
        frames = env.views({"a": "top", "b": -1}, width=96, height=48)
        assert frames["a"].shape == (48, 96, 3)
        assert not np.array_equal(frames["a"], frames["b"])
        assert env.render().shape == (64, 64, 3)
        np.testing.assert_array_equal(env.state, before)
        assert env.data.time == stamp
    finally:
        env.close()
