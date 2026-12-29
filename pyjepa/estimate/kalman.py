"""Batched state estimation. Functions act on individual vectors, filters on batches."""

from __future__ import annotations

from collections import deque
from math import pi

import torch


def _sym(p):
    return (p + p.mT) * 0.5


def _wrap(x, angles):
    ids = [i for i in angles if i < x.size(-1)]
    if not ids:
        return x
    out = x.clone()
    out[..., ids] = (x[..., ids] + pi).remainder(2 * pi) - pi
    return out


def _linearize(fn, inputs, jac):
    values = torch.vmap(fn)(*inputs)
    if isinstance(jac, torch.Tensor):
        return values, jac
    return values, torch.vmap(jac or torch.func.jacrev(fn))(*inputs)


def _gain(cross, var):
    return torch.cholesky_solve(cross.mT, torch.linalg.cholesky(_sym(var))).mT


def _limit(d):
    # Upper 0.999 chi-square quantiles. Wilson-Hilferty for larger sensors.
    if d <= 6:
        return (10.828, 13.816, 16.266, 18.467, 20.515, 22.458)[d - 1]
    return d * (1 - 2 / (9 * d) + 3.090232 * (2 / (9 * d)) ** 0.5) ** 3


class EKF:
    """Extended Kalman filter with optional analytic Jacobians and delayed updates.

    Pass unbatched motion(x, u) and sensor(x) functions. Call reset with
    (batch, state) and (state,state) or batched covariances. Set gate=None
    to disable rejection. Delay is measured in predict calls.
    """

    def __init__(
        self,
        motion,
        sensor,
        Q,
        R,
        *,
        angles=(),
        sensor_angles=None,
        motion_jac=None,
        sensor_jac=None,
        gate="auto",
        lag=8,
    ):
        self.motion, self.sensor = motion, sensor
        self.Q, self.R = Q, R
        self.angles = tuple(angles)
        self.sensor_angles = self.angles if sensor_angles is None else tuple(sensor_angles)
        self.motion_jac, self.sensor_jac = motion_jac, sensor_jac
        self.gate = gate
        if lag < 0:
            raise ValueError("lag must be nonnegative")
        self.history = deque(maxlen=lag + 1)

    def reset(self, mean, cov):
        if mean.ndim != 2:
            raise ValueError("Use mean of shape (batch, state)")
        self.mean = _wrap(mean, self.angles)
        self.initial_mean = self.mean.clone()
        self.initial = cov.to(mean).expand(len(mean), -1, -1).clone()
        self.cov = self.initial.clone()
        self.surprise = mean.new_zeros(len(mean))
        self.streak = self.surprise.long()
        self.rejected = self.streak.bool()
        self.history.clear()
        self._remember(None)
        return self

    def _remember(self, action):
        self.history.append((self.mean, self.cov, self.streak, action, []))

    def _transition(self, u):
        x, F = _linearize(self.motion, (self.mean, u), self.motion_jac)
        return x, F @ self.cov @ F.mT, self.cov @ F.mT

    def predict(self, action):
        x, p, self.cross = self._transition(action)
        self.mean = _wrap(x, self.angles)
        self.cov = _sym(p + self.Q.to(p))
        self._remember(action)
        return self.mean

    def _measurement(self, sensor, jac, R, angles):
        z, H = _linearize(sensor, (self.mean,), jac)
        cross = self.cov @ H.mT
        S = _sym(H @ cross + R)
        K = _gain(cross, S)
        residual = torch.eye(self.mean.shape[-1], device=z.device, dtype=z.dtype) - K @ H
        # Joseph form avoids subtracting nearly equal matrices.
        return z, S, K, residual @ self.cov @ residual.mT + K @ R @ K.mT

    def update(self, z, *, sensor=None, R=None, sensor_jac=None, angles=None, delay=0):
        if z is None:
            return self.mean
        if not 0 <= delay < len(self.history):
            raise ValueError("Measurement outside replay buffer")
        args = dict(sensor=sensor, R=R, sensor_jac=sensor_jac, angles=angles)
        if delay:
            entries = list(self.history)[-delay:]
            for _ in entries:
                self.history.pop()
            self.mean, self.cov, self.streak, _, previous = self.history[-1]
            for obs, opts in previous.copy():
                self._correct(obs, **opts)
            self.update(z, **args)
            for _, _, _, action, updates in entries:
                self.predict(action)
                for obs, opts in updates:
                    self.update(obs, **opts)
            return self.mean
        self._correct(z, **args)
        self.history[-1][-1].append((z, args))
        return self.mean

    def _correct(self, z, sensor, R, sensor_jac, angles):
        if sensor is None:
            sensor = self.sensor
            if sensor_jac is None:
                sensor_jac = self.sensor_jac
        angles = self.sensor_angles if angles is None else angles
        R = (self.R if R is None else R).to(self.mean)
        expected, S, K, p = self._measurement(sensor, sensor_jac, R, angles)
        if z.shape != expected.shape:
            raise ValueError("Measurement shape must match sensor output")
        valid = torch.isfinite(z).all(-1)
        y = _wrap(torch.where(valid[:, None], z - expected, 0.0), angles).unsqueeze(-1)
        d2 = (y.mT @ torch.cholesky_solve(y, torch.linalg.cholesky(S))).flatten()
        self.surprise = d2.masked_fill(~valid, float("nan"))
        limit = _limit(z.size(-1)) if self.gate == "auto" else self.gate
        bad = valid & (d2 > (float("inf") if limit is None else limit))
        recover = bad & (self.streak >= 3)
        self.rejected = bad & ~recover
        self.streak = torch.where(self.rejected, self.streak + 1, 0)
        keep = valid & ~self.rejected
        corrected = _wrap(self.mean + (K @ y).squeeze(-1), self.angles)
        self.mean = torch.where(keep[:, None], corrected, self.mean)
        self.cov = torch.where(keep[:, None, None], _sym(p) + recover[:, None, None] * self.initial, self.cov)


class KalmanFilter(EKF):
    """Linear state transition F x + B u and observation H x."""

    def __init__(self, F, B, H, Q, R, **kwargs):
        super().__init__(
            lambda x, u: F @ x + B @ u, lambda x: H @ x, Q, R, motion_jac=F, sensor_jac=H, **kwargs
        )


class UKF(EKF):
    """Unscented filter using symmetric sigma points and circular means."""

    def _points(self, fn, angles):
        d = self.mean.size(-1)
        delta = torch.linalg.cholesky(self.cov).mT * (d**0.5)
        dx = torch.cat([delta, -delta], 1)
        points = _wrap(self.mean[:, None] + dx, self.angles)
        values = fn(points)
        center = values.mean(1)
        for i in angles:
            if i < values.size(-1):
                v = values[:, :, i]
                center[:, i] = torch.atan2(v.sin().mean(1), v.cos().mean(1))
        dy = _wrap(values - center[:, None], angles)
        return center, dy.mT @ dy / (2 * d), dx.mT @ dy / (2 * d)

    @torch.no_grad()
    def _transition(self, u):
        return self._points(
            lambda x: torch.vmap(torch.vmap(self.motion, in_dims=(0, None)))(x, u), self.angles
        )

    @torch.no_grad()
    def _measurement(self, sensor, jac, R, angles):
        z, var, cross = self._points(torch.vmap(torch.vmap(sensor)), angles)
        S = _sym(var + R)
        K = _gain(cross, S)
        return z, S, K, self.cov - K @ S @ K.mT


def fit_noise(motion, sensor, held_out, eps=1e-6, *, model=None):
    """Fit Q and R from independent held-out state, action and measurement sequences."""
    x, u, z = (held_out[k] for k in ("state", "action", "measurement"))
    if x.ndim != 3 or u.size(1) < x.size(1) - 1:
        raise ValueError("Expected batch, time, feature axes")

    def cov(errors):
        errors = errors.flatten(0, 1)
        errors = errors[torch.isfinite(errors).all(-1)]
        if len(errors) < 2:
            raise ValueError("Need two finite residuals")
        centered = errors - errors.mean(0)
        return centered.mT @ centered / (len(errors) - 1) + eps * torch.eye(
            errors.size(-1), device=x.device, dtype=x.dtype
        )

    pred = torch.vmap(motion)(x[:, :-1].flatten(0, 1), u[:, : x.size(1) - 1].flatten(0, 1))
    Q, R = cov(x[:, 1:] - pred.reshape_as(x[:, 1:])), cov(z - torch.vmap(torch.vmap(sensor))(x))

    if model is not None:
        net = getattr(model, "model", model)
        net.filter_noise = {"Q": Q.detach().cpu(), "R": R.detach().cpu()}
    return Q, R


def smooth(kf, actions, measurements):
    """RTS smoother from a reset filter. Return means and covariances (batch,time,...)."""
    means, covs, priors = [], [], []
    for t, z in enumerate(measurements.unbind(1)):
        if t:
            kf.predict(actions[:, t - 1])
            priors.append((kf.mean, kf.cov, kf.cross))
        kf.update(z)
        means.append(kf.mean)
        covs.append(kf.cov)
    for t in reversed(range(len(priors))):
        x, p, c = priors[t]
        gain = _gain(c, p)
        dx = _wrap(means[t + 1] - x, kf.angles)
        means[t] = _wrap(means[t] + (gain @ dx.unsqueeze(-1)).squeeze(-1), kf.angles)
        covs[t] = _sym(covs[t] + gain @ (covs[t + 1] - p) @ gain.mT)
    return torch.stack(means, 1), torch.stack(covs, 1)
