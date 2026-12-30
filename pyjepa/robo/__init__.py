"""Optional robot data and control adapters. Backends load on first use."""

from pathlib import Path

from .control import PID, astar
from .episodes import from_lerobot, from_rlds, from_rosbag
from .grasp import grasp
from .linear import LinearPlant
from .navigation import OccupancyGrid, rrt
from .ros import ROSRecorder, capture_ros

REACHER = Path(__file__).with_name("reacher.xml")
__all__ = [
    "PID",
    "REACHER",
    "LinearPlant",
    "OccupancyGrid",
    "ROSRecorder",
    "astar",
    "capture_ros",
    "from_lerobot",
    "from_rlds",
    "from_rosbag",
    "grasp",
    "rrt",
]
