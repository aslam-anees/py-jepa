# Studio workspaces · 0.7 preview

Use Python 3.11 or 3.12 for the full preview. From a checkout of the `robo-0.7` branch, run `python -m pip install -e ".[robo,matlab,vla]"` and then `pyjepa studio`. Pick individual extras if you only need one workflow.

| Workspace | Start here | Result |
| --- | --- | --- |
| JEPA | Training, Health and Inspect | Learned embeddings, forecasts and diagnostics |
| VLA | Policy lab | Actions conditioned on camera pixels and an instruction |
| Robotics | Simulator, Planner, Recordings and Control design | Physics experiments, trajectory clips and feedback responses |

The default installation still includes local JEPA training, the two-room simulator and the small imitation policy. No ROS distribution, MATLAB, model weights or external policy servers are installed automatically.

## Robotics without a local ROS installation

For a saved bag, install `[robo]` and open **Robotics → Recordings → ROS bag**. Enter the path on the Studio machine. Capture a window, inspect each image and the action traces, then download the clip. See [recording formats](robo.md#bring-recordings) for topic types and timestamps.

For live capture, run [rosbridge](https://github.com/RobotWebTools/rosbridge_suite) on the ROS side. The workstation only needs the Python client. Use a trusted bridge over a private link. For example, forward the robot's loopback port to the workstation with an SSH tunnel. Studio defaults to `ws://127.0.0.1:9090`. To use another trusted endpoint, set `PYJEPA_ROSBRIDGE_URL` before starting Studio.

```python
from pyjepa.robo import capture_ros

clip = capture_ros("ws://127.0.0.1:9090", image="/camera/image_raw",
                   action="/cmd", state="/joint_states", window=7, max_age=.1)
```

The client subscribes to raw RGB8/BGR8 Image, Float32MultiArray (or Float64MultiArray with precision=64) and optional JointState topics, then closes after one clip. Use fully qualified topic names. Each image takes the last received command and joint reading. Network delay and ordering can repeat or skip a command. Use this only for held commands with acceptable receipt-time skew. The final action is zero padding. For existing ROS nodes see [ROSRecorder](robo.md#record-live-ros-2-windows).

## Control design with numeric MATLAB files

Install `[matlab]` for SciPy. **Robotics → Control design** compares a mass and spring or your own state-space plant under free motion and full-state feedback. A positive effort penalty weights control inputs against unit state cost. Compare the first output and final state norm, then export the gain and traces.

Export ordinary numeric matrices from MATLAB, including a scalar sample time in seconds.

```matlab
[A,B,C,D] = ssdata(sys);
Ts = sys.Ts;
save('plant.mat','A','B','C','D','Ts','-v7')
```

```python
import numpy as np
from pyjepa.robo import LinearPlant

plant = LinearPlant.from_mat("plant.mat", dt=.02)  # Ts=0, zero-order hold
n, m = plant.B.shape
gain = plant.lqr(np.eye(n), .5 * np.eye(m))
trace = plant.simulate(np.zeros((250, m)), initial=np.ones(n), gain=gain)
```

For an already discrete plant omit dt. Outputs are sampled before each update. The state after the last input is in final_state. Feedback assumes full state access and unconstrained actuators. The numeric workflow uses no MATLAB runtime. Running MATLAB functions still requires the separate MATLAB Engine.

## VLA policy lab

Select **Local imitation** and train. Hold the starting height fixed, then switch between the upper and lower shelf instructions. Compare the initial action, trajectory and final error. The two shelf positions are goal coordinates in the left room. The blue dot is the simulated robot.

The reference policy learns ordered word embeddings that modulate spatial image features. Training uses both instructions at each of 512 sampled positions. Supervision comes from a clipped proportional controller at rest. At evaluation the policy only receives RGB and the selected instruction. It has a closed command vocabulary. For your own data use BCHW uint8 RGB or floats in [0,1] with one instruction and target action vector per image.

```python
import torch
from pyjepa.vla import CommandPolicy

bundle = torch.load("command_policy.pt", map_location="cpu", weights_only=True)
policy = CommandPolicy(bundle["instructions"], bundle["action_dim"])
policy.load_state_dict(bundle["weights"])
policy.eval()
```

## External policies

Install `[vla]` on Python 3.11+ for the [vla-eval](https://pypi.org/project/vla-eval/) 0.11 client. Keep the actual policy runtime in its own environment. Set `PYJEPA_VLA_URL` to the trusted WebSocket endpoint before launching Studio. **Policy lab → External vla-eval** sends the selected image, instruction and optional state when you click **Send observation**. The server receives these data. Studio displays the returned action and never sends it to hardware.

```python
import asyncio
from pyjepa.vla import remote_action

# frame is a uint8 HWC RGB array
action = asyncio.run(remote_action("ws://127.0.0.1:8000", {"front": frame},
                                   "Move to the upper shelf"))
```

Each request starts an independent episode. Camera keys, required state, normalization, action units and instruction format depend on the server. The integration test runs a real vla-eval server with the local trained policy. For larger experiments see [OpenVLA](https://github.com/openvla/openvla) and [LeRobot FineART-VLA](https://huggingface.co/docs/lerobot/en/fineart_vla). These require their own compatible serving configuration, model access and hardware. [VLAStudio](https://pypi.org/project/vlastudio/) is an independent environment manager. PyJEPA does not install its pinned dependencies or assume its policies speak the vla-eval protocol.

## Compare two instructions from the same pose

After training the local policy, move **Blend language features**. At zero the original instruction controls the agent. At one the other instruction controls it. Intermediate values linearly interpolate the learned scale and bias before the action head. Both trajectories use the same starting pose and measure distance to the original goal. The weights stay fixed. This small experiment takes inspiration from [Latent Space Programming](https://latent-space-programming.github.io/). It only affects the built-in two-command policy.

## Capture, simulate and replay

**Studio → Inputs** opens with file uploads. Camera and microphone capture require an explicit selection and browser permission on localhost or HTTPS. Browser captures go to the machine running Studio. Inspect RGB pixels or a PCM waveform and export the data. External policy requests have a separate send button.

**Policy lab → Prepare ROS 2 bag** exports a replayable archive with the simulation clock. Extract the archive before reading it. You can also record directly from Python.

```python
from pyjepa.robo import record_rollout
from pyjepa.sim.worlds import Rooms
from pyjepa.vla.reach import COMMANDS, rollout, train

policy, _ = train()
trace = rollout(policy, COMMANDS[0])
record_rollout("shelf_bag", trace["pixels"], trace["action"], dt=Rooms.dt)
```

Use a new directory for each bag. Each command applies from its associated image to the next image. The terminal image has a zero command. The underlying `pyjepa.robo.Graph` provides in-process nodes, namespaces, typed Jazzy topics, bounded subscriber queues, timers and SQLite recording through rosbags. Call `graph.advance(seconds)` to drive simulated time. Network discovery, DDS and distributed QoS remain ROS responsibilities.

For contact physics see [Pen lift and spin](pen.md). To render synchronized simulated cameras, run `python examples/aloha_views.py /path/to/mujoco_menagerie/aloha/scene.xml` with the [Menagerie ALOHA assets](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/aloha). The NPZ stores three views and 16 named joint positions. FineART requires a calibrated conversion to its 14-value observation convention.

## Loopback policy servers

Run `python -m pyjepa.vla.serve reach` with the VLA extra. Start Studio in another terminal with `PYJEPA_VLA_URL=ws://127.0.0.1:8000 pyjepa studio`. Use a simulated RGB frame and one of the two shelf commands.

The experimental pretrained adapters have separate runtime dependencies. Use a dedicated environment per checkpoint with `.[vla,openvla]` or `.[vla,fineart]`. Review all local checkpoint code before using `python -m pyjepa.vla.serve openvla --path /path/to/snapshot --trust-code` or the equivalent `fineart` command. OpenVLA defaults to bridge_orig normalization. FineART requires synchronized high and wrist views, state and access to its tokenizer. The optional tests in `tests/test_pretrained_vla.py` use PYJEPA_OPENVLA or PYJEPA_FINEART and PYJEPA_FINEART_SAMPLE. Full checkpoint inference is pending verification.

## Recover a missed grasp

Open **Robotics → Simulator → MuJoCo gripper**. Try 0.2 N per jaw with the default 100 g block and friction 0.8. Set **Maximum retries** to 2 and press **Test grip**. Compare the first and second lifts against the force and jaw opening plots.

```python
from pyjepa.robo import grasp

trace = grasp(0.2, retries=2)
print(trace["lifted"], trace["attempt"][-1], trace["force"][-1])
```

Inspired by the [INTACT-Zero re-grasp demonstration](https://roboparty.github.io/INTACT-Zero/), this simulation uses a rule-based controller with direct access to block height. Each lift lasts 1.5 seconds. If the block finishes at or below 10 cm above its starting height, the controller opens the jaws and returns to table height in the same scene. It adds 1 N per jaw on each retry and stops at success, the retry limit or 10 N. The default is a single attempt. Enabling retries adds per-step attempt numbers (zero during recovery), signed force per jaw in newtons and opening in metres to the trace.
