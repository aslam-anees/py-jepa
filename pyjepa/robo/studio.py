"""Interactive experiment with the packaged planar reacher."""


def arm_lab(chart, download):
    import numpy as np
    import streamlit as st

    from pyjepa import robo, sim

    st.caption("Planar reacher · 45 cm and 35 cm links · 50 Hz torque control · ±2 N·m")
    with st.form("arm_control"):
        a, b = st.columns(2)
        x = a.slider("Target X (cm)", -80, 80, 40)
        y = b.slider("Target Y (cm)", -80, 80, 30)
        a, b, c = st.columns(3)
        kp = a.slider("Proportional gain", 0.0, 20.0, 5.0)
        ki = b.slider("Integral gain", 0.0, 5.0, 0.0)
        kd = c.slider("Velocity gain", 0.0, 3.0, 1.0)
        if not st.form_submit_button("Run reach"):
            return
    try:
        env = sim.make(f"mujoco:{robo.REACHER}", size=320, camera="top")
    except ImportError as exc:
        st.info(str(exc))
        return
    try:
        target = np.array([x, y, 0.0]) / 100
        env.reset(options={"qpos": [-0.2, 0.4]})
        solution = env.ik("tip", target)
        if not solution.converged:
            st.warning(
                f"Solver failed to reach the target. Best error {solution.error * 100:.2f} cm. Try a different target."
            )
            return
        goal = np.r_[solution.qpos, 0.0, 0.0]
        pid = robo.PID(env.dt, env.bounds, kp=kp, ki=ki, kd=kd)
        states, actions, tip = [env.state], [], [env.data.site("tip").xpos.copy()]
        for _ in range(150):
            actions.append(pid(states[-1], goal))
            states.append(env.step(actions[-1])[0])
            tip.append(env.data.site("tip").xpos.copy())
        error = np.linalg.norm(np.array(tip) - target, axis=1) * 100
        a, b = st.columns([1, 2])
        a.image(env.render(), caption="Final pose · top camera")
        with b:
            st.metric("Final position error", f"{error[-1]:.2f} cm")
            chart(
                "tracking",
                [("Tip error (cm)", (np.arange(len(error)) * env.dt).tolist(), error.tolist())],
                xlabel="Time (s)",
            )
        download(
            "Trace",
            "reach",
            {"state": states, "action": actions, "tip": tip, "target": target, "dt": env.dt},
            "reach",
        )
    finally:
        env.close()


def grasp_lab(chart, download):
    import streamlit as st

    from pyjepa.robo import grasp

    st.caption("Lift a free block 15 cm with parallel jaws. Success requires a final lift above 10 cm.")
    with st.form("gripper"):
        a, b, c = st.columns(3)
        force = a.slider("Force per jaw (N)", 0.0, 10.0, 3.0, 0.1)
        friction = b.slider("Sliding friction", 0.01, 2.0, 0.8, 0.01)
        mass = c.slider("Block mass (g)", 10, 1000, 100, 10)
        retries = st.slider(
            "Maximum retries", 0, 5, 0, help="After a missed lift, reopen and add 1 N per jaw up to 10 N."
        )
        submitted = st.form_submit_button("Test grip", type="primary")
    if not submitted and "grasp_result" not in st.session_state:
        st.info("Try 0.2 N with one retry to see the jaws lose contact and recover.")
        return
    try:
        if submitted:
            st.session_state.grasp_result = grasp(
                force, friction=friction, mass=mass / 1000, render=True, retries=retries, diagnostics=True
            )
        trace = st.session_state.grasp_result.copy()
    except ImportError as exc:
        st.info(str(exc))
        return
    a, b = st.columns([1, 2])
    a.image(trace.pop("image"), caption="Final pose · front camera")
    with b:
        st.metric("Final lift", f"{100 * (trace['height'][-1] - 0.025):.1f} cm")
        st.write("Lift succeeded" if trace["lifted"] else "Lift below threshold")
        time = trace["time"].tolist()
        chart(
            "lift_chart",
            [
                ("Lift (cm)", time, ((trace["height"] - 0.025) * 100).tolist()),
                ("Slip (cm)", time, (trace["slip"] * 100).tolist()),
            ],
            xlabel="Time (s)",
        )
    loads = trace["pad_force"]
    chart(
        "contact_load",
        [(name, time, loads[:, i].tolist()) for i, name in enumerate(("Left pad (N)", "Right pad (N)"))],
        xlabel="Time (s)",
    )
    st.caption("Measured normal force on the block. Floor contacts are excluded.")
    if "attempt" in trace:
        count = int(trace["attempt"][-1])
        st.caption(
            f"{count} lift attempts · final grip {trace['force'][-1]:g} N per jaw · negative force opens the jaws"
        )
        chart("grip_force", [("Jaw force (N)", time, trace["force"].tolist())], xlabel="Time (s)")
        chart(
            "grip_opening", [("Jaw opening (cm)", time, (100 * trace["opening"]).tolist())], xlabel="Time (s)"
        )
    download("Trace", "grasp", trace, "grasp")


def pen_lab(chart, download):
    import json

    import streamlit as st

    from .pen import SpinPolicy, dex5s_summary, render_pen, spin_trials

    mode = st.radio("Task", ["Parallel jaws", "Unitree Dex5s report"], horizontal=True)
    if mode == "Unitree Dex5s report":
        file = st.file_uploader("JSON from Unitree evaluate.py", type="json")
        if file is None:
            return
        try:
            report = json.loads(file.getvalue())
            stats = dex5s_summary(report)
        except (ValueError, RecursionError) as exc:
            st.error(str(exc))
            return
        a, b, c = st.columns(3)
        a.metric("Mean across clips", f"{stats['mean_success_rate']:.1%}")
        b.metric("Pooled stable trials", f"{stats['pooled_success_rate']:.1%}")
        c.metric("Unstable trials excluded", stats["unstable"])
        st.json(report.get("config", {}))
        st.dataframe(report["clips"])
        return
    st.caption(
        "Lift a loose pen and spin it three turns in two seconds. Both thicknesses start at the same sampled poses."
    )
    with st.form("pen_controls"):
        a, b, c = st.columns(3)
        force = a.slider("Force per jaw (N)", 0.0, 5.0, 0.45, 0.05)
        speed = b.slider("Wrist speed (rad/s)", 0.0, 40.0, 18.0)
        ramp = c.slider("Spin ramp (s)", 0.02, 1.0, 0.25, 0.01)
        n = a.selectbox("Trials per radius", [8, 32, 128], index=1)
        seed = b.number_input("Pose seed", 0, 99999, 74)
        if st.form_submit_button("Compare grips"):
            policy = SpinPolicy(force, speed, ramp)
            try:
                runs = {
                    r: spin_trials(policy, trials=n, radius=r, seed=seed, trace=True) for r in (0.008, 0.0088)
                }
            except ImportError:
                st.info("Install pyjepa[robo] to run the simulation.")
                return
            st.session_state.pen_runs = (policy, seed, runs)
    if "pen_runs" not in st.session_state:
        return
    policy, seed, runs = st.session_state.pen_runs
    st.caption(
        f"Last run · {policy.force:g} N · {policy.speed:g} rad/s · {policy.ramp:g} s ramp · seed {seed}"
    )
    step = st.slider("Replay first pose · milliseconds", 2, 2000, 2000, 2) // 2 - 1
    for col, (radius, row) in zip(st.columns(2), runs.items()):
        with col:
            st.metric(
                f"{radius * 1000:g} mm radius", f"{row['success'].sum()} / {len(row['success'])} successful"
            )
            st.caption(f"{row['retained'].sum()} retained · {(~row['stable']).sum()} unstable")
            try:
                st.image(render_pen(row["qpos"][step], radius=radius))
            except RuntimeError as exc:
                st.warning(f"Rendering unavailable · {exc}")
            download(
                "Trace",
                f"pen-{radius}",
                dict(row, radius=radius, seed=seed, force=policy.force, speed=policy.speed, ramp=policy.ramp),
                f"pen_{radius}",
            )
    chart(
        "pen_turns",
        [
            (f"{r * 1000:g} mm · turns", v["time"][::5].tolist(), v["rotation"][::5].tolist())
            for r, v in runs.items()
        ],
        xlabel="Time (s)",
    )
