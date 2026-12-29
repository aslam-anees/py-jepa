import numpy as np
import pytest
import torch

from pyjepa.estimate import EKF, UKF, KalmanFilter, fit_noise, smooth


def setup(dtype=torch.float64):
    I = torch.eye(2, dtype=dtype)
    F = I.clone()
    F[0, 1] = 0.1
    return F, I, I[:1], I * 0.01, I[:1, :1] * 0.04


def test_reference():
    ref = pytest.importorskip("filterpy.kalman").KalmanFilter(dim_x=2, dim_z=1, dim_u=2)
    F, B, H, Q, R = setup()
    ref.F, ref.B, ref.H, ref.Q, ref.R = [a.numpy() for a in (F, B, H, Q, R)]
    ref.x = np.zeros(2)
    k = KalmanFilter(F, B, H, Q, R, gate=None).reset(torch.zeros(1, 2).double(), B)
    for t in range(100):
        u = torch.tensor([[0.01, 0.02]], dtype=torch.double)
        z = torch.tensor([[np.sin(t / 20)]])
        k.predict(u)
        k.update(z)
        ref.predict(u[0].numpy())
        ref.update(z[0].numpy())
        np.testing.assert_allclose(ref.x, k.mean[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(ref.P, k.cov[0].numpy(), atol=1e-6)


def test_stability():
    F, B, H, Q, R = setup(torch.float32)
    k = KalmanFilter(F, B, H, Q, R).reset(torch.zeros(1, 2), B)
    for _ in range(10000):
        k.predict(torch.zeros(1, 2))
        k.update(torch.zeros(1, 1))
        assert torch.linalg.cholesky_ex(k.cov).info.item() == 0


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_equivalent(cls):
    F, B, H, Q, R = setup()
    a = cls(lambda x, u: F @ x + B @ u, lambda x: H @ x, Q, R)
    b = KalmanFilter(F, B, H, Q, R)
    for k in [a, b]:
        k.reset(torch.zeros(3, 2).double(), B)
        for _ in range(15):
            k.predict(torch.ones(3, 2).double() * 0.01)
            k.update(torch.ones(3, 1).double())
    torch.testing.assert_close(a.mean, b.mean)
    torch.testing.assert_close(a.cov, b.cov)
    k = cls(lambda x, u: x + u, lambda x: x, Q, R.expand(2, 2) + Q, angles=[0])
    k.reset(torch.tensor([[3.13, 0.0]]).double(), Q)
    k.predict(torch.zeros_like(k.mean))
    k.update(torch.tensor([[-3.13, 0.0]]).double())
    assert k.mean[0, 0].abs() > 3 and k.surprise.item() < 0.1


def test_late():
    _, B, *_ = setup()
    x = torch.zeros(1, 2).double()
    z = x[:, :1] + 0.4
    a, b = [KalmanFilter(*setup()).reset(x, B) for _ in range(2)]
    for i in range(6):
        for k in (a, b):
            k.predict(x + 0.01)
            if i != 2 or k is a:
                k.update(z + i * 0.01)
    b.update(z + 0.02, delay=3)
    torch.testing.assert_close(a.mean, b.mean)
    torch.testing.assert_close(a.cov, b.cov)
    for _ in range(3):
        a.update(z + 100)
        assert a.rejected.item()
    a.update(z + 100)
    assert not a.rejected.item()


def test_noise():
    torch.manual_seed(5)
    x = torch.randn(128, 80, 2).cumsum(1) * 0.1
    u = torch.zeros_like(x)
    z = x + 0.25 * torch.randn_like(x)
    f = lambda x, u: x + u
    h = lambda x: x
    q, r = fit_noise(f, h, dict(state=x[:64], action=u[:64], measurement=z[:64]))
    k = EKF(f, h, q, r, gate=None)
    initial = torch.zeros_like(x[64:, 0])
    k.reset(initial, q)
    ds = []
    for v in z[64:].unbind(1):
        k.predict(initial)
        k.update(v)
        ds.append(k.surprise)
    assert 0.8 < torch.stack(ds).mean() / 2 < 1.3
    y, p = smooth(k.reset(initial, q), u[64:], z[64:])
    assert (y - x[64:]).square().mean() < (z[64:] - x[64:]).square().mean()


def test_persist_noise(tmp_path):
    import pyjepa as pj

    run = pj.JEPA("temporal")
    x = torch.randn(4, 8, 2)
    q, r = fit_noise(
        lambda x, u: x + u,
        lambda x: x,
        dict(state=x, action=x, measurement=x + 0.01 * torch.randn_like(x)),
        model=run,
    )
    run.save(tmp_path / "run.pt")
    for model in (pj.open(tmp_path / "run.pt"), pj.JEPA.load(tmp_path / "run.pt").model):
        torch.testing.assert_close(model.filter_noise, dict(Q=q, R=r))
