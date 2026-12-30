# Pen lift and spin

Can a three-parameter controller keep a pen in its grip as the diameter changes? Open **Robotics → Simulator → MuJoCo pen** in Studio. Run the default comparison, then try 0.30 N per jaw with the same seed. Scrub the first pose and download the numeric traces. The same experiment runs headless.

```python
from pyjepa.robo import SpinPolicy, spin_trials

run = spin_trials(SpinPolicy(force=0.45), trials=32, seed=74, trace=True)
print(run["success"].mean(), run["turns"][0])
```

## What counts

A free 20 g capsule starts on a table. A parallel gripper closes, lifts and rotates its wrist. MuJoCo computes contacts. The controller ramps grip force over 100 ms, lifts from 0.2 to 0.5 s and begins spinning at 0.55 s. Measure the unwrapped azimuth of the pen axis from 0.55 to 2 s. Success requires at least three net turns. Throughout that interval the center must stay above 75 mm, within 45 mm of the wrist axis, with horizontal axis projection above 0.8. Nonfinite states and stalled simulation time count as failures.

Offsets are uniform within ±2 mm across the jaws, ±12 mm along the nominal pen direction and ±0.2 radians in yaw. Each comparison reuses the offsets. The trace contains all offsets and per-trial scores, plus the first trial's full time series. Rotation in the replay starts at the first recorded pose.

## Reproduce the CPU benchmark

```sh
python -m pip install -e ".[robo]"
python benchmarks/pen_spin.py --output pen-results.json
```

Eight forces each saw the same 128 calibration poses at 8 mm radius (seed 73). The explicit objective was success count, breaking ties toward lower force. We then tested on 1,024 new poses per condition (seed 74). The wrist used 18 rad/s with a 0.25 s ramp except for the stationary control.

| Force per jaw | 8 mm radius | 8.8 mm radius |
| --- | ---: | ---: |
| 0.30 N | 273/1,024 | 909/1,024 |
| 0.45 N selected | 1,024/1,024 | 1,024/1,024 |
| 1.00 N | 1,024/1,024 | 1,024/1,024 |
| 1.00 N stationary | 0/1,024 | 0/1,024 |

[Recorded results](../benchmarks/pen-results.json) include library versions, retention, unstable counts and median turns for retained pens. These 9,216 rollouts use a fixed gripper, friction and mass. The high scores apply only to this narrow pose distribution. The wrist supplies rotation mechanically.

## Unitree Dex5s

The five-finger task has its own physics and scoring. Choose **Unitree Dex5s report** and upload the JSON written by [Unitree evaluate.py](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/3f11f6ecd60caf33df4acaa15f22f1a0933143ef/evaluate.py). Studio reads the clip rows, checks stable counts and rates, and reports the mean across clips, pooled successes divided by stable trials and the excluded unstable count. Review the protocol before comparing runs. The importer runs offline. Running the hand policy itself requires the upstream environment.
