"""Opt-in browser capture and bounded PCM audio previews."""

import io
import wave

import numpy as np
import streamlit as st


def image_input(label, key, *, limit=10):
    """Leave camera capture disabled until explicitly selected."""
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True, key=key + "_source")
    if source == "Camera":
        st.caption("The browser sends the snapshot to this Studio session when you take a photo.")
        return st.camera_input("Take a photo", key=key + "_camera")
    return st.file_uploader(label, type=["png", "jpg", "jpeg", "webp"], key=key, max_upload_size=limit)


def read_pcm(data):
    """Decode 16-bit WAV to samples × channels without mixing channels."""
    with wave.open(io.BytesIO(data), "rb") as stream:
        rate = stream.getframerate()
        n = stream.getnframes()
        channels = stream.getnchannels()
        if stream.getsampwidth() != 2 or not 1 <= channels <= 2 or not 0 < n <= min(rate * 120, 6000000):
            raise ValueError("Use 16-bit mono or stereo PCM WAV up to 120 seconds and 6 million frames.")
        pcm = stream.readframes(n)
        if len(pcm) != 2 * n * channels:
            raise ValueError("Truncated WAV recording")
    return np.frombuffer(pcm, dtype="<i2").reshape(n, channels).astype(np.float32) / 32768, rate


def inputs(chart, download):
    st.caption(
        "Choose a file or enable a browser device. Captures go to the Studio host. For private experiments run on localhost. No robot connection is needed."
    )
    channel = st.radio("Signal", ["Vision", "Audio"], horizontal=True)
    if channel == "Vision":
        from PIL import Image, ImageOps

        file = image_input("RGB image", "media_frame")
        if file is None:
            return
        try:
            with Image.open(file) as image:
                if image.width * image.height > 8000000:
                    st.warning("Choose an image under 8 megapixels.")
                    return
                frame = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, Image.DecompressionBombError):
            st.warning("Cannot decode the image.")
            return
        st.image(frame, width=min(frame.width, 640), caption=f"{frame.width} × {frame.height} RGB")
        out = io.BytesIO()
        frame.save(out, format="PNG")
        st.download_button("Download PNG", out.getvalue(), "frame.png", "image/png", on_click="ignore")
        download("RGB tensor", "frame", {"pixels": np.asarray(frame).transpose(2, 0, 1)}, "media_rgb")
        return
    source = st.radio("Audio source", ["Upload", "Microphone"], horizontal=True)
    if source == "Microphone":
        st.caption("Start and stop recording in the browser. The recording goes to Studio when you stop.")
        file = st.audio_input("Record audio", sample_rate=16000)
    else:
        file = st.file_uploader("PCM WAV", type=["wav"], max_upload_size=24)
    if file is None:
        return
    data = file.getvalue()
    try:
        samples, rate = read_pcm(data)
    except (ValueError, EOFError, wave.Error):
        st.warning(
            "Choose a complete 16-bit mono or stereo PCM WAV, up to two minutes and six million frames."
        )
        return
    st.audio(data, format="audio/wav")
    a, b, c = st.columns(3)
    a.metric("Duration", f"{len(samples) / rate:.2f} s")
    b.metric("Sample rate", f"{rate:,} Hz")
    c.metric("Peak amplitude", f"{np.max(np.abs(samples)):.3f}")
    # Preserve short transients even in long recordings.
    span = max(1, (len(samples) + 999) // 1000)
    peaks = np.maximum.reduceat(np.abs(samples), np.arange(0, len(samples), span), axis=0)
    times = (np.arange(len(peaks)) * span / rate).tolist()
    if len(peaks) > 1:
        chart(
            "mic_levels",
            [(f"Channel {i + 1}", times, v.tolist()) for i, v in enumerate(peaks.T)],
            xlabel="Peak amplitude over time (s)",
        )
    st.download_button("Download WAV", data, "recording.wav", "audio/wav", on_click="ignore")
    download("Samples", "audio", {"samples": samples, "sample_rate": rate}, "media_audio")
