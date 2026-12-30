from pathlib import Path

import pytest

import pyjepa as pj

st = pytest.importorskip("streamlit.testing.v1")
from pyjepa import studio

APP = Path(studio.__file__).with_name("app.py")


@pytest.mark.parametrize("sample", [False, True])
def test_pages(tmp_path, monkeypatch, sample):
    monkeypatch.setenv("PYJEPA_RUNS", str(tmp_path))
    if sample:
        run = pj.JEPA("lewm", encoder="vit_micro", img_size=32, patch_size=8, action_dim=2)
        run.fit(
            pj.sim.collect(pj.sim.make("rooms", size=32), episodes=2),
            device="cpu",
            output_dir=tmp_path / "example",
            callbacks=[pj.CollapseMonitor()],
        )
    assert not st.AppTest.from_file(str(APP), default_timeout=60).run().exception
    source = APP.read_text(encoding="utf8").rsplit("main()", 1)[0]
    for page in (
        "overview",
        "training",
        "compare",
        "health",
        "inspect",
        "models",
        "simulator",
        "planner",
        "connect",
    ):
        result = st.AppTest.from_string(source + page + "()", default_timeout=90).run()
        assert not result.exception, (page, result.exception)


def test_start_and_stop(tmp_path, monkeypatch):
    """Exercise the actual navigation, worker subprocess and stop marker."""
    import json
    import os
    import time

    monkeypatch.setenv("PYJEPA_RUNS", str(tmp_path))
    monkeypatch.setenv("PYJEPA_DEVICE", "cpu")
    monkeypatch.setenv("PYTHONPATH", str(APP.parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    ui = st.AppTest.from_file(str(APP), default_timeout=60).run()
    ui.button(key="over_new").click().run()
    ui.button(key="new_start").click().run()
    assert not ui.exception
    run = next(tmp_path.iterdir())
    try:
        for _ in range(240):
            if (run / "metrics.jsonl").exists():
                break
            time.sleep(0.25)
        ui.run()
        ui.button(key="train_stop").click().run()
        assert not ui.exception
    finally:
        (run / "STOP").touch()
    for _ in range(240):
        state = json.loads((run / "studio.json").read_text())["state"]
        if state != "running":
            break
        time.sleep(0.25)
    assert state == "stopped", (run / "train.log").read_text()[-1000:]
    assert (run / "checkpoints/last.pt").exists()


def test_workspaces():
    source = APP.read_text(encoding="utf8").rsplit("main()", 1)[0]
    for page, label in [
        ("policy", "Train policy"),
        ("controls", "Compare responses"),
        ("recordings", "Capture clip"),
    ]:
        ui = st.AppTest.from_string(source + page + "()", default_timeout=60).run()
        assert not ui.exception
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.exception
        if page == "policy":
            assert ui.metric[2].value == "Yes"
            ui.radio[0].set_value("Move to the lower shelf").run()
            assert not ui.exception and ui.metric[2].value == "Yes"
            next(s for s in ui.slider if s.label.startswith("Blend language")).set_value(1.).run()
            assert not ui.exception and ui.metric[2].value == "No"
        if page == "controls" and ui.metric:
            assert float(ui.metric[1].value) < float(ui.metric[0].value)
        if page == "recordings":
            assert ui.warning
