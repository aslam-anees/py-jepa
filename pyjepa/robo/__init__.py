"""Optional robot data and control adapters. Backends load on first use."""

from pathlib import Path

from .control import PID, astar
from .dynamics import InverseDynamics
from .episodes import from_lerobot, from_rlds, from_rosbag
from .graph import Graph
from .grasp import grasp
from .linear import LinearPlant
from .navigation import OccupancyGrid, rrt
from .pen import SpinPolicy, dex5s_summary, render_pen, spin_trials
from .record import record_rollout
from .ros import ROSRecorder, capture_ros

REACHER = Path(__file__).with_name("reacher.xml")
__all__ = [
    "PID",
    "REACHER",
    "Graph",
    "InverseDynamics",
    "LinearPlant",
    "OccupancyGrid",
    "ROSRecorder",
    "SpinPolicy",
    "astar",
    "capture_ros",
    "dex5s_summary",
    "from_lerobot",
    "from_rlds",
    "from_rosbag",
    "grasp",
    "record_rollout",
    "render_pen",
    "rrt",
    "spin_trials",
]
