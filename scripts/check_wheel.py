"""Run outside the checkout after installing the wheel."""

import re
import sys
import time
import zipfile
from importlib.metadata import metadata, requires
from pathlib import Path

import torch  # noqa: F401 - measure import after torch

start = time.perf_counter()
import pyjepa

assert not {"pyjepa.vla", "vla_eval", "rclpy", "mujoco", "rosbags", "streamlit", "gymnasium", "warp", "matlab", "scipy", "newton"}.intersection(sys.modules)
elapsed = time.perf_counter() - start
root = Path(__file__).resolve().parents[1]
wheel = Path(sys.argv[1])
assert not Path(pyjepa.__file__).resolve().is_relative_to(root / "pyjepa")
assert elapsed < 1, elapsed
assert wheel.stat().st_size < 1_000_000
assert len([r for r in requires("pyjepa") if "extra ==" not in r]) <= 6
base = [r.lower().split(";")[0] for r in requires("pyjepa") if "extra ==" not in r]
assert not any(r.startswith(("newton", "warp-lang", "matlabengine", "gymnasium", "scipy")) for r in base)

description = metadata("pyjepa").get_payload()
for name in ("training", "planner", "simulator"):
    assert (
        f"https://raw.githubusercontent.com/aslam-anees/py-jepa/src/docs/images/studio-{name}.jpg"
        in description
    )
    assert (root / "docs" / "images" / f"studio-{name}.jpg").read_bytes().startswith(b"\xff\xd8")
with zipfile.ZipFile(wheel) as archive:
    for path in ["pyjepa/py.typed", "pyjepa/robo/reacher.xml", "pyjepa/robo/gripper.xml", "pyjepa/robo/pen.xml", "pyjepa/vla/__init__.py"]:
        assert path in archive.namelist()
    for path in (root / "configs").glob("*.yaml"):
        assert archive.read("pyjepa/configs/" + path.name) == path.read_bytes()
        assert pyjepa.load_config(Path("configs") / path.name)
scope = {}
blocks = re.findall(r"```python\n(.*?)```", (root / "README.md").read_text(encoding="utf8"), re.S)
for i, block in enumerate(blocks):
    program = compile(block, f"README example {i + 1}", "exec")
    if i < 3 or any(
        s in block for s in ("best_action_seq = planner(", "cem  = CEMPlanner(cfg)", "action = policy.act(")
    ):
        exec(program, scope)
print(f"{len(blocks)} examples compiled, quickstarts and planning ran, import {elapsed:.3f}s")
