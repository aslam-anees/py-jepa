"""Numeric state-space exchange with MATLAB and discrete feedback design."""

import numpy as np


def _matrix(name, value):
    x = np.asarray(value)
    if x.ndim != 2 or x.dtype.kind not in "iuf" or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite real matrix")
    return x.astype(float, copy=True)


class LinearPlant:
    """Discrete state-space system with zero-order hold for continuous inputs."""

    def __init__(self, A, B, C, D, *, dt, continuous=False):
        a, b, c, d = (_matrix(name, x) for name, x in zip("ABCD", (A, B, C, D)))
        n, m, p = a.shape[0], b.shape[1], c.shape[0]
        if a.shape != (n, n) or b.shape != (n, m) or c.shape != (p, n) or d.shape != (p, m):
            raise ValueError("Expected A(n,n), B(n,m), C(p,n), D(p,m)")
        if not 0 < dt < np.inf:
            raise ValueError("Use a positive finite time step in seconds")
        if continuous:
            from scipy.signal import cont2discrete

            a, b, c, d, _ = cont2discrete((a, b, c, d), dt)
        self.A, self.B, self.C, self.D, self.dt = a, b, c, d, float(dt)

    @classmethod
    def from_mat(cls, source, *, dt=None):
        """Read A,B,C,D and scalar Ts (zero means continuous) from a numeric MAT file."""
        from ..io import load_mat

        values = load_mat(source, indices=())
        if not {"A", "B", "C", "D", "Ts"}.issubset(values):
            raise ValueError("Save numeric A, B, C, D and Ts in the MAT file")
        ts = values["Ts"]
        if ts.size != 1 or ts.dtype.kind not in "iuf" or not 0 <= ts.item() < np.inf:
            raise ValueError("Ts must be a nonnegative scalar")
        sample = float(ts.item())
        if not sample and dt is None:
            raise ValueError("Specify dt for continuous models with Ts=0")
        if sample and dt is not None and not np.isclose(sample, dt, atol=0):
            raise ValueError("Use the original sample time for a discrete plant")
        return cls(*(values[key] for key in "ABCD"), dt=sample or dt, continuous=sample == 0)

    def lqr(self, Q, R):
        """Return the discrete LQR gain for full-state feedback u = -Kx."""
        from scipy.linalg import solve_discrete_are

        q, r = _matrix("Q", Q), _matrix("R", R)
        for name, weight, size in (("Q", q, len(self.A)), ("R", r, self.B.shape[1])):
            if weight.shape != (size, size) or not np.allclose(weight, weight.T):
                raise ValueError(f"{name} must be symmetric with shape ({size}, {size})")
        if np.linalg.eigvalsh(q).min() < 0 or np.linalg.eigvalsh(r).min() <= 0:
            raise ValueError("Q must be positive semidefinite and R positive definite")
        p = solve_discrete_are(self.A, self.B, q, r)
        return np.linalg.solve(r + self.B.T @ p @ self.B, self.B.T @ p @ self.A)

    def simulate(self, inputs, *, initial=None, gain=None):
        """Apply u[t] = inputs[t] - gain @ x[t]. Include the final state separately."""
        u = _matrix("inputs", inputs)
        n, m = self.B.shape
        if u.shape[1] != m:
            raise ValueError(f"Expected inputs with {m} columns")
        k = np.zeros((m, n)) if gain is None else _matrix("gain", gain)
        x = np.zeros(n) if initial is None else np.asarray(initial)
        if k.shape != (m, n) or x.shape != (n,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Check initial state and feedback gain dimensions")
        states = np.empty((len(u) + 1, n))
        states[0] = x
        with np.errstate(over="raise", invalid="raise"):
            for i in range(len(u)):
                u[i] -= k @ states[i]
                states[i + 1] = self.A @ states[i] + self.B @ u[i]
            y = states[:-1] @ self.C.T + u @ self.D.T
        if not all(np.isfinite(v).all() for v in (u, states, y)):
            raise FloatingPointError("Nonfinite response. Check stability and time horizon.")
        return {
            "time": np.arange(len(u)) * self.dt,
            "state": states[:-1],
            "action": u,
            "output": y,
            "final_state": states[-1],
        }
