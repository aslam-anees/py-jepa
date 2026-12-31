import numpy as np
import pytest
import torch

from pyjepa import JEPA, robo, sim


def robot(**options):
    pytest.importorskip("mujoco")
    return sim.make(f"mujoco:{robo.REACHER}", size=32, camera="top", **options)


def test_control(tmp_path):
    env = robot()
    target = [0.4, 0.3, 0.0]
    solution = env.ik("tip", target)
    assert solution.converged and not env.ik("tip", [4.0, 3.0, 0.0]).converged
    assert not env.state.any()
    np.testing.assert_allclose(env.scan([0.2, 1, 0], [-np.pi / 2, np.pi / 2], max_range=2), [0.965, 2])
    with pytest.raises(ValueError):
        env.step([0, 3])
    goal = np.r_[solution.qpos, 0.0, 0.0]
    policy = robo.PID(env.dt, env.bounds)
    report = sim.evaluate(env, policy, planner="policy", episodes=2, steps=150, goal=goal, artifacts=tmp_path)
    assert report.success_rate == 1 and report.final_distance < report.random_final_distance
    assert len(list(tmp_path.glob("*.npz"))) == 4
    env.reset(options={"qpos": solution.qpos})
    np.testing.assert_allclose(env.data.site("tip").xpos, target, atol=1e-4)
    env.mj.mj_saveModel(env.model, str(tmp_path / "arm.mjb"))
    binary = sim.make(f"mujoco:{tmp_path}/arm.mjb")
    assert binary.action_dim == 2


def test_lewm():
    env = robot()
    try:
        clips = sim.collect(env, episodes=2, steps=8, clips_per_episode=2)
        assert clips["pixels"].shape == (4, 7, 3, 32, 32)
        assert clips["pixels"].max() > 0
        assert not clips["action"][:, -1].any()
        env.data.qpos[:] = clips["state"][0, 0, :2]
        env.data.qvel[:] = clips["state"][0, 0, 2:]
        np.testing.assert_allclose(env.step(clips["action"][0, 0])[0], clips["state"][0, 1], atol=1e-5)
        model = JEPA("lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2)
        loss = model.training_step(clips).loss
        assert loss.isfinite()
        loss.backward()
    finally:
        env.close()


def test_rows():
    image = torch.ones(3, 8, 8)
    rows = [
        {
            "episode_index": ep,
            "frame_index": i,
            "action": [i],
            "observation.image": image,
            "observation.state": [i],
        }
        for ep in range(2)
        for i in (0, 1, 3, 4, 5, 6)
    ]
    clips = list(robo.from_lerobot(rows, window=3))
    assert len(clips) == 4 and clips[-1]["ep_idx"].tolist() == [1, 1, 1]
    assert clips[0]["action"].flatten().tolist() == [3, 4, 0]
    steps = [
        {"observation": {"image": image.permute(1, 2, 0)}, "action": [i], "is_last": i == 3} for i in range(6)
    ]
    result = list(robo.from_rlds([{"steps": steps}], window=3))
    assert len(result) == 2 and torch.equal(result[0]["pixels"], clips[0]["pixels"])


def test_bag(tmp_path):
    pytest.importorskip("rosbags")
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](0, 0), "cam")
    layout = types["std_msgs/msg/MultiArrayLayout"]([], 0)
    bag = tmp_path / "record"
    with Writer(bag, version=9) as writer:
        image = writer.add_connection("/rgb", "sensor_msgs/msg/Image", typestore=store)
        control = writer.add_connection("/cmd", "std_msgs/msg/Float32MultiArray", typestore=store)
        for i in (0, 1, 2, 9, 10):
            stamp = i * 40_000_000
            cmd = types[control.msgtype](layout, np.array([i], np.float32))
            frame = types[image.msgtype](header, 1, 1, "bgr8", 0, 4, np.array([1, 2, 3, 0], np.uint8))
            if i != 2:
                writer.write(control, stamp, store.serialize_cdr(cmd, control.msgtype))
            writer.write(image, stamp + 1, store.serialize_cdr(frame, image.msgtype))
    clips = list(robo.from_rosbag(bag, image="/rgb", action="/cmd", window=2, max_age=0.04))
    assert len(clips) == 2
    assert clips[-1]["action"].flatten().tolist() == [9, 0]
    assert clips[0]["pixels"][0, :, 0, 0].tolist() == [3, 2, 1]


def test_grid_pid():
    grid = np.eye(4, dtype=bool)
    assert not robo.astar(grid, (0, 1), (1, 0))
    grid[2, 2] = False
    path = robo.astar(grid, (0, 1), (1, 0))
    assert len(path) == 7 and not any(grid[c] for c in path)
    pid = robo.PID(0.1, [[-1, 1]], kp=1, ki=1)
    for _ in range(20):
        assert pid([0, 0], [5, 0])[0] == 1
    assert pid([0, 0], [0, 0])[0] == 0
    pid([0, 0], [0.5, 0])
    assert pid.integral[0] > 0
    pid.reset()
    assert pid.integral[0] == 0


def test_lab():
    pytest.importorskip("mujoco")
    st = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path

    from pyjepa import studio

    source = Path(studio.__file__).with_name("app.py").read_text(encoding="utf8").rsplit("main()", 1)[0]
    ui = st.AppTest.from_string(source + "simulator()", default_timeout=60).run()
    ui.selectbox(key="sim_source").select("MuJoCo arm").run()
    next(s for s in ui.slider if s.label == "Target X (cm)").set_value(35)
    next(b for b in ui.button if b.label == "Run reach").click().run()
    assert not ui.exception
    assert float(ui.metric[0].value.split()[0]) < 1


def test_grid_from_real_scan():
    env = robot()
    origin = [0.205, 0.505, 0.0]
    angles = [-np.pi / 2, np.pi / 2]
    grid = robo.OccupancyGrid((201, 201), 0.01, origin=(-1.0, -1.0))
    scan = env.scan(origin, angles, max_range=0.4)
    grid.update(origin[:2], angles, scan, max_range=0.4)
    assert not grid.blocked(unknown=False).any()
    grid.update(origin[:2], angles, env.scan(origin, angles, max_range=1.0), max_range=1.0)
    hit = grid.cell([0.205, 0.035])
    assert grid.blocked(unknown=False)[hit]
    assert not grid.blocked()[grid.cell(origin[:2])]
    assert grid.blocked(radius=0.02, unknown=False)[hit[0] + 2, hit[1]]


def test_rrt():
    from pyjepa.robo.navigation import _line

    grid = np.zeros((21, 21), bool)
    grid[:16, 10] = True
    path = robo.rrt(grid, (2, 2), (2, 18), seed=2)
    assert path and path == robo.rrt(grid, (2, 2), (2, 18), seed=2)
    assert all(not grid[p] for a, b in zip(path, path[1:]) for p in _line(a, b))
    assert not robo.rrt([[0, 1], [1, 0]], (0, 0), (1, 1), iterations=10)


def test_grasp_physics():
    pytest.importorskip("mujoco")
    held = robo.grasp(2, render=True)
    assert held["lifted"] and held["image"].shape == (256, 256, 3)
    assert held["contacts"].max() >= 2
    for trace in (robo.grasp(0.2), robo.grasp(2, mass=0.9), robo.grasp(2, friction=0.05)):
        assert not trace["lifted"]
        assert trace["slip"][-1] > 0.1


def test_gripper_lab():
    pytest.importorskip("mujoco")
    st = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path

    from pyjepa import studio

    source = Path(studio.__file__).with_name("app.py").read_text(encoding="utf8").rsplit("main()", 1)[0]
    ui = st.AppTest.from_string(source + "simulator()", default_timeout=60).run()
    ui.selectbox(key="sim_source").select("MuJoCo gripper").run()
    next(b for b in ui.button if b.label == "Test grip").click().run()
    assert not ui.exception
    assert float(ui.metric[0].value.split()[0]) > 10
    next(s for s in ui.slider if s.label == "Maximum retries").set_value(2)
    next(s for s in ui.slider if s.label == "Force per jaw (N)").set_value(0.2)
    next(b for b in ui.button if b.label == "Test grip").click().run()
    assert not ui.exception and float(ui.metric[0].value.split()[0]) > 10


def test_retry_failed_grasp():
    pytest.importorskip("mujoco")
    first = robo.grasp(0.2)
    recovered = robo.grasp(0.2, retries=2)
    assert not first["lifted"] and recovered["lifted"]
    assert recovered["attempt"][-1] == 2
    np.testing.assert_allclose(recovered["height"][:300], first["height"])
    recovery = recovered["attempt"] == 0
    assert recovered["opening"][recovery].max() > 0.09
    assert recovered["force"][recovery].min() < 0
    assert recovered["force"][-1] == pytest.approx(1.2)
    assert robo.grasp(2, retries=2)["attempt"][-1] == 1
    heavy = robo.grasp(0.2, mass=0.9, retries=2)
    assert not heavy["lifted"] and heavy["attempt"][-1] == 3
    with pytest.raises(ValueError):
        robo.grasp(retries=-1)


def test_inverse_supervision():
    head = robo.InverseDynamics(4, 2)
    z = torch.randn(3, 5, 4, requires_grad=True)
    commands = torch.randn(3, 5, 2)
    loss = head.loss(z, commands)
    torch.testing.assert_close(loss, head.loss(z, commands[:, :-1]))
    loss.backward()
    assert z.grad.abs().sum() > 0
    assert head.net[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        head.loss(z, commands[:, :1])


def test_gripper_contacts():
    pytest.importorskip("mujoco")
    result = robo.grasp(2, diagnostics=True)
    assert result["pad_force"].shape == (300, 2)
    assert not result["pad_force"][0].any()
    np.testing.assert_allclose(result["pad_force"][-1], [2, 2], atol=0.05)
    assert result["qpos"].shape[0] == len(result["time"])
