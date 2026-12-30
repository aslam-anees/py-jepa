import io
import wave

import numpy as np
import pytest


def test_pcm_channels_and_truncation():
    pytest.importorskip("streamlit")
    from pyjepa.studio.media import read_pcm

    out = io.BytesIO()
    frames = np.array([[0, 16384], [-32768, 0]], dtype="<i2")
    with wave.open(out, "wb") as stream:
        stream.setparams((2, 2, 16000, 0, "NONE", ""))
        stream.writeframes(frames.tobytes())
    audio, rate = read_pcm(out.getvalue())
    assert rate == 16000
    np.testing.assert_array_equal(audio, [[0, 0.5], [-1.0, 0.0]])
    with pytest.raises(ValueError):
        read_pcm(out.getvalue()[:-2])


def test_capture_is_opt_in():
    st = pytest.importorskip("streamlit.testing.v1")
    ui = st.AppTest.from_string(
        "from pyjepa.studio.media import inputs\ninputs(None,None)", default_timeout=30
    ).run()
    assert not ui.get("camera_input") and not ui.get("audio_input")
    ui.radio[1].set_value("Camera").run()
    assert ui.get("camera_input") and not ui.exception
    ui.radio[0].set_value("Audio").run()
    assert not ui.get("camera_input") and not ui.get("audio_input")
    ui.radio[1].set_value("Microphone").run()
    assert ui.get("audio_input") and not ui.exception
