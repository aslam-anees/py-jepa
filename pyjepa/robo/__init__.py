"""Optional robot data and control adapters. Backends load on first use."""

from pathlib import Path

from .control import PID, astar
from .episodes import from_lerobot, from_rlds, from_rosbag
from .grasp import grasp
from .navigation import OccupancyGrid, rrt
from .ros import ROSRecorder

REACHER = Path(__file__).with_name("reacher.xml")
__all__ = [
    "PID",
    "REACHER",
    "OccupancyGrid",
    "ROSRecorder",
    "astar",
    "from_lerobot",
    "from_rlds",
    "from_rosbag",
    "grasp",
    "rrt",
]
