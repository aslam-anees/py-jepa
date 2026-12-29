"""Experimental local MATLAB Engine bridge for trusted step functions."""

import re

import numpy as np


class MatlabEnv:
    def __init__(self, name, *, initial=(0.0,), action_dim=1, steps=240):
        if not re.fullmatch(r"[A-Za-z]\w*", name, re.ASCII):
            raise ValueError("Pass a MATLAB function name")
        self.initial = np.asarray(initial, dtype=float).reshape(-1)
        if not len(self.initial) or min(action_dim, steps) < 1:
            raise ValueError("Invalid state, controls or steps")
        try:
            import matlab.engine
        except ImportError as exc:
            raise ImportError("Install MATLAB and the matching matlabengine package") from exc
        self.matlab, self.name, self.action_dim, self.steps = matlab, name, action_dim, steps
        self.engine = matlab.engine.start_matlab()
        self.reset()

    def reset(self, *, seed=None, options=None):
        self.state, self.t = self.initial.copy(), 0
        return self.state.copy(), {}

    def step(self, action):
        u = np.asarray(action, dtype=float).reshape(self.action_dim)
        result = self.engine.feval(
            self.name, self.matlab.double(self.state.tolist()), self.matlab.double(u.tolist()), nargout=1
        )
        state = np.asarray(result, dtype=float).reshape(self.initial.shape)
        if not np.isfinite(state).all():
            raise ValueError("MATLAB returned non-finite state")
        self.state = state
        self.t += 1
        return state.copy(), -float(u @ u), False, self.t >= self.steps, {}

    def close(self):
        if self.engine is not None:
            self.engine.quit()
            self.engine = None
