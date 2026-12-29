# Robot observations and control in 0.6.1

## Train with synchronized cameras and joint sensors

Use channels-first frames in a consistent camera order. With multiple cameras the input is
`(batch, time, views, channels, height, width)`. The encoder shares weights across views.
The projector fuses the resulting features and joint readings. With one camera, keep the
original `(batch, time, channels, height, width)` shape. For a single goal use the same shapes
without the time axis, plus `goal_joints`.

```python
import torch
import pyjepa as pj

# A trusted tensor recording with pixels, joints and action columns.
data = torch.load("recording.pt", weights_only=True)
run = pj.JEPA("lewm", encoder="vit_micro", img_size=64, patch_size=8,
              action_dim=2, num_cameras=2, joint_dim=4,
              action_mean=[0., 0.], action_scale=[2., 3.])
run.fit(data, batch_size=8, output_dir="runs/robot")
run.save("robot.pt")
features = pj.Experiment.load("robot.pt").encode(data)
```

Supply physical actions in training, inference and planning. The saved action encoder
applies `(u - mean) / scale`. Use positive scales from the training data. Each action
moves the current state to the next. The final action in collected clips is padding.
The MATLAB ONNX exporter handles single RGB inputs without joint features.

## Estimate state

```python
import pyjepa as pj
from pyjepa.estimate import fit_observer

env = pj.sim.make("rooms", size=32)
train = pj.sim.collect(env, episodes=250, seed=21, smooth=True)
held_out = pj.sim.collect(env, episodes=50, seed=22)
world = pj.open("rooms.pt")  # trained 32px LeWM, history_size=3
kf = fit_observer(world, train, held_out, positions=2)
```

On rooms and arm, `smooth=True` creates noisy position readings, applies an RTS smoother
to each complete episode and returns `measurement` and `smoothed_state` alongside the
original truth. Set `measurement_std` to change noise. For other systems pass your calibrated
filter to `pyjepa.estimate.smooth`. Offline smoothing uses future observations.

`fit_observer` fits a residual motion network and an embedding readout using observations
and autoregressive predictions. Supply independent validation episodes for noise calibration.
Initialize the returned EKF with `kf.reset(mean, covariance)`, then call `predict(action)`
and `update(measurement)` as readings arrive. Use another `update` with its own `sensor`
and `R` for each additional instrument. Without state labels use
`fit_pca_filter(embeddings, actions, dimensions=8)`. Initialize the affine state by
concatenating the current and previous `kf.readout(z)` and a column of ones.

For physical-state costs wrap `StateCost(kf.motion, distance)` in
`WorldModelPolicy(model, solver, config, filter=kf)`. Pass batched `goal_state` and optional
`measurement` to `act`. A filtered policy executes one action per call. Reset between episodes.
For image-space costs use `LatentHistory(world)` and `advance(frame)` for the first frame,
then `advance(frame, action, present=valid, observer=kf)` to replace missing or rejected
embeddings with predictions. Use only one owner of predict/update per step.

`PlanConfig` accepts scalar or per-axis `action_min`, `action_max` and `fallback_action`.
Set `max_variance` in squared state units. A `timeout_ms` deadline is checked between
iterations and after the solver returns. A slow kernel or custom solver may still block.
These controls are for simulation and do not provide hard real-time robot safety.

### Measured dropout experiment

Run `python benchmarks/missing_frames.py rooms.pt` with a trained rooms export.
The local 18-epoch run used 50 paired goals per seed, up to 60 actions and 30% missing
frames after initialization. Success means reaching the goal at least once.

| Seed | Predicted gaps only | With EKF |
| --- | ---: | ---: |
| 17 | 32 | 32 |
| 77 | 37 | 34 |
| 137 | 36 | 35 |
| Total | 105/150 | 101/150 |

Filtering stays opt-in. The result describes one trained model. In the separate
`python benchmarks/filters.py` test the offline smoother reduced mean position error
in all six noisy, missing and outlier cases across rooms and arm.

## Newton

Install `pip install "pyjepa[nvidia]"` on Python 3.11+. From the repository root run

```python
import pyjepa as pj

env = pj.sim.make("newton:examples/pendulum.urdf", num_envs=64, device="cpu", size=32)
try:
    clips = pj.sim.collect(env, episodes=64, steps=24)
    def feedback(state, goal):
        return (4 * (goal[:, :1] - state[:, :1]) - state[:, 1:]).clamp(-1, 1)
    report = pj.sim.evaluate(env, feedback, planner="policy", episodes=64,
                             goal=[0.15, 0.], tolerance=0.1, steps=120)
    print(report)
finally:
    env.close()
```

The [Newton](https://newton-physics.github.io/newton/latest/guide/overview.html) adapter
uses fixed-base URDFs, joint forces, and state vectors of joint coordinates then velocities.
The RGB view is a schematic XZ projection from body origins to centers of mass. It does
not render meshes. The step reward is negative squared control effort times the timestep.
Evaluation compares final state error with uniform random controls and saves torch replays.
For CUDA set `device="cuda"`. Run `python benchmarks/newton_speed.py --device cuda`
for synchronized 1, 64 and 1024 environment physics timings, excluding rendering.

## Live MATLAB (experimental)

Install MATLAB and its matching [MATLAB Engine for Python](https://www.mathworks.com/help/matlab/apiref/matlab.engine.start_matlab.html)
separately. The `matlab` extra is for MAT files. Place a trusted function such as
[pendulum_step.m](../examples/pendulum_step.m) on the MATLAB path. It receives state and
action row vectors and returns a state of the same length.

```python
from pyjepa import sim
env = sim.make("matlab:pendulum_step", initial=[0., 0.], action_dim=1)
try:
    for _ in range(120):
        state, reward, terminated, truncated, info = env.step([1.])
finally:
    env.close()
```

The environment reuses one engine until closed. Studio runs a fixed-length trace on
request. Only open trusted functions and URDF files on a private local Studio server.
Run `python -m pytest tests/test_robot.py -k matlab_engine -rs` with the matching engine
installed to exercise the included function. A skip is not a live verification.
