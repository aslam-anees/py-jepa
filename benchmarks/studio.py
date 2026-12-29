"""Compare training throughput with and without Studio refreshing the training page."""

import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def watch(folder):
    from streamlit.testing.v1 import AppTest

    from pyjepa import studio

    os.environ["PYJEPA_RUNS"] = str(folder)
    app = Path(studio.__file__).with_name("app.py")
    source = app.read_text(encoding="utf8").rsplit("main()", 1)[0]
    page = AppTest.from_string(source + "training()", default_timeout=30)
    while True:
        page.run()
        assert not page.exception
        (folder / "ready").touch()
        time.sleep(2)


def benchmark(folder):
    import torch

    from pyjepa import JEPA

    torch.set_num_threads(2)
    torch.manual_seed(1)
    x = torch.randn(512, 3, 32, 32)
    durations = {False: [], True: []}

    def train(index):
        model = JEPA("ijepa", encoder="vit_micro", img_size=32, patch_size=8, pred_depth=1)
        start = time.perf_counter()
        model.fit(
            x,
            epochs=6,
            device="cpu",
            batch_size=16,
            output_dir=folder / str(index),
            progress=False,
            save_every_epochs=0,
        )
        return time.perf_counter() - start

    train(0)
    for i, active in enumerate([False, True, True, False, False, True], 1):
        if active:
            proc = subprocess.Popen([sys.executable, __file__, str(folder)])
            for _ in range(300):
                if (folder / "ready").exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("Studio failed")
                time.sleep(0.1)
        try:
            durations[active].append(train(i))
            if active:
                assert proc.poll() is None and (folder / "ready").exists()
        finally:
            if active:
                proc.terminate()
                proc.wait()
                (folder / "ready").unlink(missing_ok=True)
    print(durations)
    print(
        "Median slowdown (%)",
        100 * (statistics.median(durations[True]) / statistics.median(durations[False]) - 1),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        watch(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as root:
            benchmark(Path(root))
