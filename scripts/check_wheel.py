"""Run outside the checkout after installing the wheel."""

import re
import sys
import time
import zipfile
from importlib.metadata import requires
from pathlib import Path

import torch

start = time.perf_counter()
import pyjepa

elapsed = time.perf_counter() - start
root = Path(__file__).resolve().parents[1]
wheel = Path(sys.argv[1])
assert not Path(pyjepa.__file__).resolve().is_relative_to(root / "pyjepa")
assert elapsed < 1, elapsed
assert wheel.stat().st_size < 1_000_000
assert len([r for r in requires("pyjepa") if "extra ==" not in r]) <= 5
with zipfile.ZipFile(wheel) as archive:
    assert "pyjepa/py.typed" in archive.namelist()
    for path in (root / "configs").glob("*.yaml"):
        assert archive.read("pyjepa/configs/" + path.name) == path.read_bytes()
        assert pyjepa.load_config(Path("configs") / path.name)
scope = {}
blocks = re.findall(r"```python\n(.*?)```", (root / "README.md").read_text(encoding="utf8"), re.S)
for i, block in enumerate(blocks):
    program = compile(block, f"README example {i + 1}", "exec")
    if i < 3:
        exec(program, scope)
print(f"{len(blocks)} examples compiled, three ran, import {elapsed:.3f}s")
