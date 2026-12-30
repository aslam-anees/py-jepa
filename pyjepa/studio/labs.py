"""Studio workspaces loaded on demand."""

import asyncio
import io
import os

import numpy as np
import streamlit as st


def policy_lab(chart, download):
    import torch

    from pyjepa.vla.reach import COMMANDS, rollout, train

    mode = st.segmented_control(
        "Policy", ["Local imitation", "External vla-eval"], default="Local imitation", selection_mode="single"
    )
    if mode == "External vla-eval":
        return _remote()
    st.caption(
        "Train a small policy on 512 simulated scenes. It recognizes two fixed instructions. Each step uses the current RGB frame and the selected instruction."
    )
    with st.form("vla_training"):
        left, right = st.columns(2)
        epochs = left.slider("Epochs", 1, 32, 16)
        seed = right.number_input("Training seed", 0, 99999, 7)
        if st.form_submit_button("Train policy", type="primary"):
            with st.spinner("Fitting image and instruction pairs"):
                model, loss = train(seed=seed, epochs=epochs)
            st.session_state["command_run"] = (model, loss, seed)
    if "command_run" not in st.session_state:
        return
    policy, loss, seed = st.session_state["command_run"]
    st.caption(f"Trained for {len(loss)} epochs · Seed {seed}")
    command = st.radio("Instruction", COMMANDS, horizontal=True)
    y = st.slider("Starting height (m)", -0.8, 0.8, 0.1, 0.05)
    other = next(c for c in COMMANDS if c != command)
    strength = st.slider(f"Blend language features toward “{other}”", 0., 1., 0., .05)
    trace = rollout(policy, command, start=(-0.65, y))
    curves = []
    if strength:
        st.caption("Both runs start from the same image. Error uses the original instruction’s goal.")
        original = trace["distance"]
        curves.append(("Original (m)", list(range(len(original))), original.tolist()))
        trace = rollout(policy, command, start=(-0.65, y), toward=other, strength=strength)
        trace.update(original_distance=original, strength=strength, toward_index=COMMANDS.index(other))
    error = trace["distance"]
    a, b, c = st.columns(3)
    a.metric("Final error", f"{100 * error[-1]:.2f} cm")
    b.metric("Final training MSE", f"{loss[-1]:.5f}")
    c.metric("Within 10 cm", "Yes" if error[-1] < 0.1 else "No")
    left, right = st.columns([1, 2])
    with left:
        step = st.slider("Replay step", 0, len(error) - 1, len(error) - 1)
        st.image(trace["pixels"][step], width=224, caption=f"Camera · step {step}")
        st.caption(f"Target XY (m) {trace['goal'].tolist()}")
    with right:
        chart("vla_error", curves + [("Distance (m)", list(range(len(error))), error.tolist())], xlabel="Step")
        chart(
            "vla_action",
            [(name, list(range(len(v))), v.tolist()) for name, v in zip(("X", "Y"), trace["action"].T)],
            xlabel="Step",
        )
    download("Rollout", "policy", trace, "vla_rollout")
    from importlib.util import find_spec

    if find_spec("rosbags") is not None and st.checkbox("Prepare ROS 2 bag"):
        import tempfile
        import zipfile
        from pathlib import Path

        from pyjepa.robo import record_rollout
        from pyjepa.sim.worlds import Rooms

        archive = io.BytesIO()
        with tempfile.TemporaryDirectory() as folder:
            bag = Path(folder) / "simulation"
            record_rollout(bag, trace["pixels"], trace["action"], dt=Rooms.dt)
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for file in bag.iterdir():
                    z.write(file, "simulation/" + file.name)
        st.download_button("Download ROS 2 bag", archive.getvalue(), "simulation.zip", on_click="ignore")
        st.caption("Replay /sim/camera/image_raw and /sim/cmd after extracting the archive.")

    out = io.BytesIO()
    torch.save({"instructions": COMMANDS, "action_dim": 2, "weights": policy.state_dict()}, out)
    st.download_button("Download policy weights", out.getvalue(), "command_policy.pt", on_click="ignore")


def _remote():
    from PIL import Image

    from pyjepa.vla import remote_action

    url = os.environ.get("PYJEPA_VLA_URL")
    if not url:
        st.info(
            "Set PYJEPA_VLA_URL to a trusted vla-eval WebSocket server before starting Studio. Install pyjepa[vla] on Python 3.11+."
        )
        return
    st.caption(
        "Send selected images, instruction and state to the configured policy server. Actions are displayed only."
    )
    from pyjepa.studio.media import image_input

    kind = st.selectbox("Server input", ["Single camera", "FineART-VLA · three cameras"])
    if kind == "Single camera":
        camera = st.text_input("Camera key", "front")
        files = {camera: image_input("Camera image", "external_vla")}
    else:
        st.caption(
            "Use synchronized views from the same simulator step and the matching 14-value ALOHA state."
        )
        files = {}
        for col, key in zip(st.columns(3), ("cam_high", "cam_left_wrist", "cam_right_wrist")):
            with col:
                files["observation.images." + key] = st.file_uploader(
                    key, type=["png", "jpg", "jpeg"], key=key, max_upload_size=10
                )
    with st.form("remote_policy"):
        instruction = st.text_input("Instruction")
        state = st.text_input("Robot state, comma separated (required for FineART-VLA)")
        if st.form_submit_button("Send observation"):
            if not instruction.strip() or any(not k.strip() or f is None for k, f in files.items()):
                st.warning("Provide the image inputs, camera keys and instruction.")
                return
            try:
                frames = {}
                for key, file in files.items():
                    with Image.open(file) as im:
                        if im.width * im.height > 8000000:
                            st.warning("Use an image under 8 megapixels.")
                            return
                        frames[key] = np.asarray(im.convert("RGB"))
                vector = [float(v) for v in state.split(",")] if state.strip() else None
                if len(files) == 3 and (
                    vector is None
                    or len(vector) != 14
                    or any(f.shape != (360, 640, 3) for f in frames.values())
                ):
                    st.warning(
                        "The base FineART-VLA model expects three 640 × 360 views and 14 state values."
                    )
                    return
                result = asyncio.run(remote_action(url, frames, instruction, state=vector, timeout=120.0))
                st.dataframe(np.atleast_2d(result))
            except Exception as exc:  # noqa: BLE001 - isolate optional server and file errors in Studio
                st.error(
                    f"Policy request failed ({type(exc).__name__}). Check the server, image and state format."
                )


def recordings(chart, download):
    from pyjepa.robo import capture_ros, from_rosbag

    source = st.radio("Input", ["ROS bag", "Live rosbridge"], horizontal=True)
    st.caption(
        "Read-only capture · raw RGB or BGR images and held Float32 or Float64 array commands. Joint positions are optional."
    )
    with st.form("recorder"):
        if source == "ROS bag":
            path = st.text_input("Local bag file or directory")
        else:
            st.caption("Using PYJEPA_ROSBRIDGE_URL or ws://127.0.0.1:9090 on the Studio host.")
            precision = st.selectbox("Command precision", [32, 64])
        image = st.text_input("Image topic", "/camera/image_raw")
        action = st.text_input("Command topic", "/cmd")
        state = st.text_input("JointState topic (optional)")
        a, b = st.columns(2)
        window = a.number_input("Frames", 2, 32, 7)
        age = b.number_input("Maximum age (s)", 0.01, 10.0, 0.1)
        if st.form_submit_button("Capture clip", type="primary"):
            options = {
                "image": image,
                "action": action,
                "state": state or None,
                "window": window,
                "max_age": age,
            }
            st.session_state.pop("ros_clip", None)
            try:
                if source == "ROS bag":
                    if not path.strip():
                        raise ValueError("Choose a local bag")
                    windows = from_rosbag(path, **options)
                    try:
                        clip = next(windows)
                    finally:
                        windows.close()
                else:
                    url = os.environ.get("PYJEPA_ROSBRIDGE_URL", "ws://127.0.0.1:9090")
                    clip = capture_ros(url, precision=precision, **options)
                st.session_state.ros_clip = (source, {k: v.numpy() for k, v in clip.items()})
            except StopIteration:
                st.warning("No aligned window. Check timestamps, age and frame count.")
            except (ImportError, ValueError) as exc:
                st.warning(str(exc))
            except Exception as exc:  # noqa: BLE001 - isolate optional server and file errors in Studio
                st.warning(f"Capture failed ({type(exc).__name__}). Check the source and topic types.")
    if "ros_clip" in st.session_state:
        label, clip = st.session_state.ros_clip
        actions = clip["action"][:-1]
        st.caption(f"{label} · {len(actions)} transitions · last command padded in export")
        i = st.slider("Frame", 0, len(actions), 0)
        st.image(clip["pixels"][i].transpose(1, 2, 0), width=320)
        chart(
            "ros_actions",
            [(f"Axis {j + 1}", list(range(len(v))), v.tolist()) for j, v in enumerate(actions.T[:8])],
            xlabel="Frame",
        )
        download("Clip", "recording", clip, "ros_recording")


def control_lab(chart, download):
    from pyjepa.robo import LinearPlant

    st.caption(
        "Compare free motion with discrete LQR feedback from the same initial state. The controller observes every state. Inputs are unconstrained."
    )
    source = st.radio("Plant", ["Mass and spring", "MAT file"], horizontal=True)
    with st.form("plant"):
        if source == "MAT file":
            file = st.file_uploader("Numeric A, B, C, D and scalar Ts", type=["mat"], max_upload_size=5)
            continuous = st.checkbox("Continuous (Ts = 0)")
        else:
            mass = st.number_input("Mass (kg)", 0.01, 100.0, 1.0)
            stiffness = st.number_input("Spring rate (N/m)", 0.01, 100.0, 3.0)
            damping = st.number_input("Damping (N·s/m)", 0.0, 50.0, 0.2)
            continuous = True
        dt = st.number_input("Sample period for continuous plants (s)", 0.001, 1.0, 0.02, format="%.3f")
        initial = st.text_input("Initial state, comma separated", "1, 0")
        cost = st.number_input("Control effort penalty", 0.01, 100.0, 0.5)
        steps = st.slider("Steps", 10, 1000, 250)
        if not st.form_submit_button("Compare responses", type="primary"):
            return
    try:
        if source == "MAT file":
            if file is None:
                raise ValueError("Choose a MAT file")
            plant = LinearPlant.from_mat(file, dt=dt if continuous else None)
        else:
            plant = LinearPlant(
                [[0, 1], [-stiffness / mass, -damping / mass]],
                [[0], [1 / mass]],
                [[1, 0]],
                [[0]],
                dt=dt,
                continuous=True,
            )
        x = [float(v) for v in initial.split(",")]
        n, m = plant.B.shape
        gain = plant.lqr(np.eye(n), np.eye(m) * cost)
        u = np.zeros((steps, m))
        free = plant.simulate(u, initial=x)
        controlled = plant.simulate(u, initial=x, gain=gain)
    except ImportError:
        st.info("Install pyjepa[matlab] for numeric control design.")
        return
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        st.warning(str(exc))
        return
    a, b = st.columns(2)
    a.metric("Open-loop final state norm", f"{np.linalg.norm(free['final_state']):.4f}")
    b.metric("LQR final state norm", f"{np.linalg.norm(controlled['final_state']):.4f}")
    chart(
        "step_response",
        [
            (name, t["time"].tolist(), t["output"][:, 0].tolist())
            for name, t in (("Open loop", free), ("LQR", controlled))
        ],
        xlabel="Time (s) · output 1",
    )
    st.caption("Feedback gain K · u = −Kx")
    st.dataframe(gain)
    download(
        "Control response",
        "lqr",
        {**controlled, "open_output": free["output"], "K": gain, "Ts": plant.dt},
        "control",
    )
