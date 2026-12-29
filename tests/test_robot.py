import pytest
import torch

import pyjepa as pj
from pyjepa.estimate import KalmanFilter, LatentHistory, StateCost, fit_observer, fit_pca_filter
from pyjepa.planning import CEMPlanner


def small(**kwargs):
    return pj.JEPA(
        "lewm",
        encoder="vit_micro",
        img_size=32,
        patch_size=8,
        action_dim=2,
        pred_depth=1,
        emb_dim=32,
        **kwargs,
    )


def test_robot_round_trip(tmp_path):
    run = small(num_cameras=2, joint_dim=4, action_mean=[0.0, 1.0], action_scale=[2.0, 3.0])
    data = pj.sim.collect(pj.sim.make("rooms", size=32), episodes=1)
    data["pixels"] = torch.stack([data["pixels"], data["pixels"].flip(-1)], 2)
    data["joints"] = data["state"]
    run.fit(data, batch_size=4, device="cpu", output_dir=tmp_path / "robot", callbacks=[pj.CollapseMonitor()])
    run.save(tmp_path / "robot.pt")
    other = pj.Experiment.load(tmp_path / "robot.pt")
    torch.testing.assert_close(run.encode(data), other.encode(data))
    other.model.eval()
    x, j = data["pixels"], data["joints"]
    info = dict(
        pixels=x[:, :2],
        joints=j[:, :2],
        goal=x[:, -1],
        goal_joints=j[:, -1],
        past_actions=data["action"][:, :1],
    )
    from pyjepa.inference.rollout import rollout_latent

    assert rollout_latent(other.model, info, torch.rand(4, 2, 2)).shape[:2] == (4, 4)
    assert other.model.get_cost(info, torch.rand(4, 2, 2, 2)).shape == (4, 2)
    torch.testing.assert_close(other.model.action_encoder.scale, torch.tensor([2.0, 3.0]))
    with pytest.raises(ValueError, match="joints"):
        other.model.encode(x)
    with pytest.raises(ValueError, match="scale"):
        small(action_scale=[1.0, 0.0])


def test_filters_and_history():
    env = pj.sim.make("rooms", size=32)
    data = pj.sim.collect(env, episodes=3, seed=1, smooth=True)
    assert data["smoothed_state"].shape == data["state"].shape
    assert data["smoothed_state"].isfinite().all()
    model = small().model.eval()
    observer = fit_observer(model, data, pj.sim.collect(env, episodes=2, seed=3), positions=2, steps=3)
    assert set(model.filter_noise) == {"Q", "R"}
    x = data["pixels"]
    z = model.encode(x).detach()
    pca = fit_pca_filter(z, data["action"], 4)
    p = pca.readout(z).flatten(0, 1)
    torch.testing.assert_close(p.std(0), torch.ones(4), atol=1e-4, rtol=1e-4)
    h = LatentHistory(model)
    h.advance(x[:, 0])
    act = data["action"][:, 0]
    pred = model.rollout_latent(dict(context_emb=h.states), act[:, None, None])[:, 0, -1]
    observer.reset(torch.full((len(x), 4), 1e3), torch.eye(4))
    observer.gate = 1.0e-10
    valid = torch.arange(len(x)) % 2 == 0
    value = h.advance(x[:, 1], act, present=valid, observer=observer)
    assert observer.rejected[valid].all()
    torch.testing.assert_close(value, pred)


def test_policy_safety():
    eye = torch.eye(2)
    kf = KalmanFilter(eye, eye, eye, 0.01 * eye, 0.01 * eye).reset(torch.zeros(2, 2), eye)
    cost = StateCost(lambda x, u: x + u, lambda x, g: (x - g).norm(dim=-1))
    cfg = pj.PlanConfig(
        horizon=2,
        action_min=[-0.1, -0.2],
        action_max=[0.3, 0.5],
        max_variance=0.1,
        fallback_action=[1.0, -1.0],
    )
    policy = pj.WorldModelPolicy(cost, CEMPlanner(cfg), cfg, filter=kf)
    goal = dict(goal_state=torch.ones(2, 2))
    fallback = torch.tensor([0.3, -0.2]).expand(2, 1, 2)
    torch.testing.assert_close(policy.act(goal), fallback)
    assert policy.fallback_reason == "uncertainty"
    policy.act(dict(**goal, measurement=torch.zeros(2, 2)))
    assert policy.fallback_reason is None
    policy.reset()
    torch.testing.assert_close(kf.cov, eye.expand(2, 2, 2))
    cfg.timeout_ms = 0
    cfg.max_variance = None
    torch.testing.assert_close(policy.act(goal), fallback)
    assert policy.fallback_reason == "timeout"


def test_two_sensor_rates():
    rng = torch.Generator().manual_seed(75)
    eye = torch.eye(1)
    truth = 0.01 * torch.randn(100, 128, 1, generator=rng).cumsum(0)
    camera = truth + 0.03 * torch.randn(truth.shape, generator=rng)
    encoder = truth + 0.08 * torch.randn(truth.shape, generator=rng)

    def error(use_camera, use_encoder):
        k = KalmanFilter(eye, eye, eye, 0.01**2 * eye, 0.08**2 * eye, gate=None).reset(
            torch.zeros(128, 1), eye
        )
        errors = []
        for t, x in enumerate(truth):
            k.predict(torch.zeros_like(x))
            if use_camera and t % 10 == 0:
                k.update(camera[t], sensor=lambda s: s, R=0.03**2 * eye)
            if use_encoder:
                k.update(encoder[t])
            errors.append((x - k.mean).square().mean())
        return torch.stack(errors).mean()

    assert error(True, True) < min(error(False, True), error(True, False))


def test_matlab_rejects_expression():
    with pytest.raises(ValueError):
        pj.sim.make("matlab:bad()")


def test_matlab_engine():
    pytest.importorskip("matlab.engine")
    from pathlib import Path

    env = pj.sim.make("matlab:pendulum_step", initial=[0, 0])
    try:
        env.engine.addpath(str(Path(__file__).resolve().parents[1] / "examples"), nargout=0)
        assert env.step([1])[0][1] == pytest.approx(1 / 120)
        assert env.step([1])[0][1] > 1 / 120
    finally:
        env.close()
