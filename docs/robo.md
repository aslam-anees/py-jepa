# Robot experiments for PyJEPA 0.7 development

Install from this branch with `python -m pip install -e ".[robo]"`. Python 3.11+ includes Studio. The ROS bag reader needs Python 3.10+. Newton remains a separate `[nvidia]` option. On headless Linux, use a working EGL setup or run under Xvfb for RGB rendering.

## Try an experiment

Run `pyjepa studio`, select **Simulator → MuJoCo arm** and click **Run reach**. Compare the final error with the velocity gain set to zero. Download the state, control and tip trace as NPZ or, with the MATLAB extra, MAT. The included planar arm has two links, torque limits and joint limits. All controls stay in simulation.

## Train on RGB clips

```python
from pyjepa import JEPA, robo, sim

env = sim.make(f"mujoco:{robo.REACHER}", size=32, camera="top")
try:
    clips = sim.collect(env, episodes=4, steps=20, seed=7)
finally:
    env.close()

net = JEPA("lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2)
net.fit(clips, epochs=1, batch_size=4, device="cpu", output_dir="runs/reacher")
```

Use a fresh output path each time. Each action advances the simulator by four physics steps by default. The last action in each clip is padding. States concatenate qpos and qvel. Reset uses the model default pose unless given `options={"qpos": values}`. The raw simulator has no task reward or termination condition. Collection and evaluation set the horizon.

For trusted local files use `sim.make("mujoco:/path/to/scene.xml")`. Keep linked assets beside the model, including when using a local MuJoCo Menagerie checkout. Compatible MJB binaries also work. URDF files generally lack actuators. Use MJCF with actuators for control or the existing Newton URDF backend. Supply `bounds=[[low, high], ...]` for unlimited actuators before random collection. The code never downloads models or weights.

## Compare a controller with random actions

```python
import numpy as np
from pyjepa import robo, sim

env = sim.make(f"mujoco:{robo.REACHER}")
try:
    result = env.ik("tip", [.4, .3, 0])
    if not result.converged:
        raise RuntimeError(result.error)
    policy = robo.PID(env.dt, env.bounds, kp=5, kd=1)
    goal = np.r_[result.qpos, 0., 0.]
    print(sim.evaluate(env, policy, planner="policy", episodes=3,
                       steps=150, goal=goal, artifacts="traces"))
finally:
    env.close()
```

Success uses the Euclidean distance to the full goal state, including velocities. Each policy and random trial starts at the same initial pose. The PID assumes one torque motor per scalar joint in joint order. IK uses damped least squares with scalar joint limits. A local solver can stall, especially at singularities. It does not check collisions. For spatial queries, `env.scan([.2, 1., 0.], [-np.pi/2], max_range=2.)` casts a horizontal ray in world coordinates. For an existing boolean obstacle grid use `robo.astar(grid, start, goal)` with (row, column) cells. Inflate obstacles for the robot footprint before planning.

## Bring recordings

```python
from itertools import islice
from torch.utils.data import default_collate
from pyjepa import robo

windows = robo.from_rosbag("recording", image="/rgb", action="/cmd",
                           state="/joint_states", max_age=.1, window=7)
clips = default_collate(list(islice(windows, 32)))
```

Use one episode per bag. Images must be raw rgb8 or bgr8. Commands are Float32MultiArray or Float64MultiArray. Optional JointState positions must retain joint order. At each image the reader holds the most recent command and joint sample by bag timestamp. Missing or stale samples and image gaps over max_age seconds interrupt windows. Use this only for held commands. Faster subframe control sequences require separate resampling. There is no live ROS node or hardware control.

For already decoded LeRobot data use `robo.from_lerobot(dataset, image="observation.images.front")` on ordered rows with CHW frames. For RLDS use `robo.from_rlds(episodes, image="image", action=lambda step: step["action"]["world_vector"])` on nested unbatched episodes with HWC frames. Both accept a state key, window and stride. Pass CPU data in uint8 or normalized [0,1] floats. Dataset downloads and decoding remain in your existing data pipeline. Match the model image size, action dimension and history plus prediction length to the clips.

## Record live ROS 2 windows

Use your existing ROS 2 Python environment with rclpy, sensor_msgs and std_msgs.
The adapter subscribes only. The application owns the executor and the node.

```python
from pyjepa.robo import ROSRecorder

recorder = ROSRecorder(node, image="/camera/image_raw", action="/cmd",
                       state="/joint_states", window=7, max_age=.1)
# While the node is spinning, poll from your application.
clip = recorder.latest()
# On episode boundaries and before destroying the node, respectively
recorder.reset()
recorder.close()
```

An incomplete or stale window returns `None`. Use `precision=64` for Float64MultiArray.
Receipt time uses the local monotonic clock. Commands are held until the next sample.
Only use this alignment for streams with negligible transport skew. The adapter stores one window and never publishes a motor command.

## Map and plan

Use world-frame XY poses in metres and world-frame angles in radians. For a robot-mounted sensor, add the heading to each beam angle. Pass the same max range for the scan and the grid. The grid treats maximum-range readings as free space, keeps unknown cells blocked by default and accepts a robot radius for obstacle inflation.

```python
import numpy as np
from pyjepa import robo, sim

env = sim.make(f"mujoco:{robo.REACHER}")
grid = robo.OccupancyGrid((100, 100), .02, origin=(-1., -1.))
angles = np.linspace(-np.pi, np.pi, 720, endpoint=False)
for xy in [(-.4, .4), (-.4, -.4), (.6, .4), (.6, -.4)]:
    ranges = env.scan([*xy, 0.], angles, max_range=3.)
    grid.update(xy, angles, ranges, max_range=3.)
env.close()
blocked = grid.blocked(radius=.05)
start, goal = grid.cell((.4, .4)), grid.cell((.4, -.4))
path = robo.astar(blocked, start, goal)
waypoints = robo.rrt(blocked, start, goal, seed=7)
```

The scan poses above are known simulation inputs. A* returns adjacent cells. RRT returns line-connected waypoints and can exhaust its sampling budget. Both return an empty list if no path is found. Verify clearance against the full robot geometry before using any path.

## Test a grip

Open **Studio → Simulator → MuJoCo gripper**. Change the mass, force per jaw and friction. The lift command starts after 0.4 seconds. A free block interacts with two pads and the floor. A lift counts as successful if the block finishes more than 10 cm above its initial height.

```python
from pyjepa import robo

trace = robo.grasp(force=2., mass=.1, friction=.8)
print(trace["lifted"], trace["slip"][-1])
```

Height and vertical slip are in metres. Contacts count all active simulation contacts, including floor contact. This small experiment illustrates sensitivity to contact parameters and does not predict the capacity of a real gripper.

### Teach the encoder about actions

Inspired by [A²-JEPA](https://github.com/lijin686686/a2-jepa), this optional inverse dynamics objective asks which command moved one embedding to the next. Use a single episode per sequence and record the action actually executed after clipping. For a LeWM model with 96-dimensional embeddings and two controls, create the head once and optimize both modules.

```python
import torch
from pyjepa.robo import InverseDynamics

head = InverseDynamics(96, 2).to(next(model.parameters()).device)
optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=1e-4)

def update(pixels, actions, prediction_loss):
    optimizer.zero_grad()
    z = model.encode(pixels)
    loss = prediction_loss + 0.1 * head.loss(z, actions)
    loss.backward()
    optimizer.step()
    return loss.detach()
```

Pass a differentiable world-model loss for the same batch. Reuse its embeddings when available to avoid a second encoder pass. Actions have shape (batch, time − 1, 2). A final unpaired command is also accepted and ignored. Save the head and optimizer for resumed training. Inference only needs the world model. This auxiliary loss alone cannot establish that a planner uses actions correctly.
