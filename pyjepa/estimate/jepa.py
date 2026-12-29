"""Fit compact observers from disjoint trajectory windows."""

from __future__ import annotations

import torch
from torch import nn

from ..explain import evaluating
from ..models.lewm import unroll
from .kalman import EKF, KalmanFilter, fit_noise


class ResidualMotion(nn.Module):
    def __init__(self, n, a, width=96):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n + a, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n)
        )

    def forward(self, x, u):
        return x + self.layers(torch.cat((x, u), -1))


def _fit(module, inputs, target, steps):
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.003)
    for i in range(steps):
        ids = torch.randint(len(target), (min(len(target), 256),), device=target.device)
        loss = (module(*(x[ids] for x in inputs)) - target[ids]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return module.eval().requires_grad_(False)


@torch.no_grad()
def _features(model, data, predict):
    device = next(model.parameters()).device
    h = model.history_size
    values = []
    with evaluating(model):
        for i in range(0, len(data["pixels"]), 64):
            batch = {k: data[k][i : i + 64].to(device) for k in ("pixels", "action", "joints") if k in data}
            result = model.encode(batch)
            z = result["emb"]
            if predict and z.size(1) > h:
                pred = unroll(model, z[:, :h], result["act_emb"], h, z.size(1) - h)
                z = torch.cat((z, pred), 1)
            values.append(z)
    return torch.cat(values)


def fit_observer(model, train, held_out, *, positions, steps=800):
    """Fit a residual transition and nonlinear position readout. Split episodes first.

    State columns must start with the observed positions followed by hidden
    variables such as velocity. Pass separate held-out episodes for calibration.
    """
    model = getattr(model, "model", model)
    if steps < 1:
        raise ValueError("Use positive training steps")
    z = _features(model, train, True)
    s, a = train["state"].to(z), train["action"].to(z)
    if not 1 <= positions <= s.size(-1):
        raise ValueError("Invalid number of observed coordinates")
    n = s.size(-1)
    motion = ResidualMotion(n, a.size(-1)).to(z)
    _fit(
        motion, [s[:, :-1].flatten(0, 1), a[:, : s.size(1) - 1].flatten(0, 1)], s[:, 1:].flatten(0, 1), steps
    )
    readout = nn.Sequential(nn.Linear(z.size(-1), 128), nn.SiLU(), nn.Linear(128, positions)).to(z)
    labels = torch.cat((s, s[:, model.history_size :]), 1)[..., :positions]
    _fit(readout, [z.flatten(0, 1)], labels.flatten(0, 1), steps)

    def sensor(x):
        return x[..., :positions]

    validation = dict(
        state=held_out["state"].to(z),
        action=held_out["action"].to(z),
        measurement=readout(_features(model, held_out, False)),
    )
    q, r = fit_noise(motion, sensor, validation, model=model)
    observer = EKF(motion, sensor, q, r)
    observer.readout = readout
    return observer


def fit_pca_filter(embeddings, actions, dimensions=8, ridge=0.001):
    """Identify an affine two-frame state model from (B,T,D) embeddings.

    State is [current PCA, previous PCA, 1]. The final coordinate encodes
    the intercept. The action at t predicts frame t+1.
    """
    if embeddings.ndim != 3 or embeddings.size(1) < 3 or not 4 <= dimensions <= 16 or ridge <= 0:
        raise ValueError("Use at least three frames, 4 to 16 components and positive ridge")
    flat = embeddings.flatten(0, 1)
    mean = flat.mean(0)
    _, scale, vh = torch.linalg.svd(flat - mean, full_matrices=False)
    if len(scale) < dimensions or scale[dimensions - 1] <= torch.finfo(flat.dtype).eps:
        raise ValueError("Insufficient embedding rank")
    axes = vh[:dimensions].T * (len(flat) - 1) ** 0.5 / scale[:dimensions]

    def project(z):
        return (z - mean) @ axes

    p = project(embeddings)
    x = torch.cat([p[:, 1:], p[:, :-1], torch.ones_like(p[:, 1:, :1])], -1)
    design = torch.cat([x[:, :-1], actions[:, 1 : p.size(1) - 1].to(x)], -1).flatten(0, 1)
    target = p[:, 2:].flatten(0, 1)

    def eye(n):
        return torch.eye(n, device=x.device, dtype=x.dtype)

    coef = torch.linalg.solve(design.T @ design + ridge * eye(design.size(1)), design.T @ target).T
    d = dimensions
    n = 2 * d + 1
    F = eye(n)
    F[:d] = coef[:, :n]
    F[d : 2 * d] = eye(n)[:d]
    B = x.new_zeros(n, actions.size(-1))
    B[:d] = coef[:, n:]
    error = target - design @ coef.T
    Q = eye(n) * 1.0e-7
    Q[:d, :d] += error.T @ error / len(error)
    kf = KalmanFilter(F, B, eye(n)[:d], Q, eye(d) * ridge)
    kf.readout = project
    return kf


class StateCost(nn.Module):
    """Score physical-state trajectories from a batched motion model and a distance function."""

    def __init__(self, motion, distance):
        super().__init__()
        self.motion = motion
        self.distance = distance

    def get_cost(self, info, actions):
        state = info["state"]
        costs = []
        for action in actions.unbind(2):
            state = self.motion(state, action)
            costs.append(self.distance(state, info["goal_state"]))
        return torch.stack(costs).mean(0) + costs[-1]


class LatentHistory:
    """Retain observed or one-step predicted LeWM embeddings, one transition per call."""

    def __init__(self, model):
        self.model = model
        self.states = None
        self.actions = None

    @torch.no_grad()
    def advance(self, pixels, action=None, *, present=None, observer=None, joints=None):
        """Use a finite placeholder or NaN for missing frames and pass the validity mask."""
        if pixels.ndim != (5 if self.model.num_cameras > 1 else 4):
            raise ValueError("Pass a single frame per environment")
        finite = torch.isfinite(pixels).flatten(1).all(1)
        present = (
            finite
            if present is None
            else finite & present.to(device=pixels.device, dtype=torch.bool).reshape(len(pixels))
        )
        inputs = dict(pixels=pixels.nan_to_num(posinf=0.0, neginf=0.0).unsqueeze(1))
        if joints is not None:
            inputs["joints"] = joints[:, None]
        with evaluating(self.model):
            z = self.model.encode(inputs)["emb"]
            if self.states is None:
                if not present.all():
                    raise ValueError("Initial frame required for every environment")
                if action is not None:
                    raise ValueError("No previous action on first frame")
                self.states = z
                return z[:, 0]
            if action is None:
                raise ValueError("Pass the action used since the previous frame")
            context = {"context_emb": self.states, "past_actions": self.actions}
            pred = self.model.rollout_latent(context, action[:, None, None])[:, 0, -1:]
            if observer is not None:
                observer.predict(action)
                measurement = observer.readout(z[:, 0])
                observer.update(measurement.masked_fill(~present[:, None], float("nan")))
                present = present & ~observer.rejected
            next_z = torch.where(present[:, None, None], z, pred)
            h = self.model.history_size
            self.states = torch.cat((self.states, next_z), 1)[:, -h:]
            if h > 1:
                u = action[:, None]
                self.actions = u if self.actions is None else torch.cat((self.actions, u), 1)[:, 1 - h :]
            return next_z[:, 0]
