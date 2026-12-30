import numpy as np
import pytest

from pyjepa.robo import SpinPolicy, dex5s_summary, spin_trials


def test_unitree_denominators():
    rows = [
        {"clip": "a", "trials": 2, "successes": 2, "unstable": 2, "success_rate": 1, "survived_fraction": 1},
        {
            "clip": "b",
            "trials": 4,
            "successes": 0,
            "unstable": 0,
            "success_rate": 0,
            "survived_fraction": 0.1,
        },
    ]
    stats = dex5s_summary({"clips": rows})
    assert stats["mean_success_rate"] == 0.5
    assert stats["pooled_success_rate"] == 1 / 3
    assert stats["unstable"] == 2
    for bad in ({"trials": 0}, {"success_rate": 0.1}, {"unstable": -1}, {"survived_fraction": float("nan")}):
        with pytest.raises(ValueError):
            dex5s_summary({"clips": [{**rows[0], **bad}]})


def test_paired_pen():
    pytest.importorskip("mujoco")
    run = spin_trials(SpinPolicy(), trials=4, trace=True)
    assert run["success"].all()
    assert run["qpos"].shape == (1000, 11)
    other = spin_trials(SpinPolicy(speed=0), trials=4, radius=0.0088, workers=2)
    np.testing.assert_array_equal(run["offsets"], other["offsets"])
    assert other["retained"].all() and not other["success"].any()
    dropped = spin_trials(SpinPolicy(force=0), trials=4)
    assert not dropped["retained"].any()
    with pytest.raises(ValueError):
        spin_trials(SpinPolicy(), radius=0)


def test_pen_studio():
    pytest.importorskip("mujoco")
    st = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path

    from pyjepa import studio

    source = Path(studio.__file__).with_name("app.py").read_text(encoding="utf8").rsplit("main()", 1)[0]
    ui = st.AppTest.from_string(source + "simulator()", default_timeout=60).run()
    ui.selectbox(key="sim_source").select("MuJoCo pen").run()
    next(b for b in ui.button if b.label == "Compare grips").click().run()
    assert not ui.exception and len(ui.metric) == 2
    ui.slider[-1].set_value(500).run()
    assert not ui.exception and len(ui.metric) == 2
    ui.radio[0].set_value("Unitree Dex5s report").run()
    assert not ui.exception and ui.get("file_uploader")
