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
        if not st.form_submit_button("Test grip"):
            return
    try:
        trace = grasp(force, friction=friction, mass=mass / 1000, render=True)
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
    download("Trace", "grasp", trace, "grasp")
