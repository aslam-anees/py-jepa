"""Feedback and grid planning utilities for simulation."""

import heapq

import numpy as np


class PID:
    """Independent joint PID with velocity feedback and conditional integration.

    State and target have layout [positions, velocities]. Gains may be scalar
    or per joint. Use only with matching torque actuators in joint order.
    """

    def __init__(self, dt, bounds, *, kp=5.0, ki=0.0, kd=1.0):
        limits = np.asarray(bounds, dtype=float)
        if limits.ndim != 2 or limits.shape[1] != 2 or not len(limits):
            raise ValueError("Expected actuator bounds of shape (joints, 2)")
        self.lo, self.hi = limits.T.copy()
        self.dt = float(dt)
        self.kp, self.ki, self.kd = [
            np.broadcast_to(np.asarray(g, float), self.lo.shape) for g in (kp, ki, kd)
        ]
        if (
            not 0 < self.dt < np.inf
            or not np.isfinite([self.lo, self.hi, self.kp, self.ki, self.kd]).all()
            or np.any(self.lo >= self.hi)
        ):
            raise ValueError("Expected positive dt, finite gains and ordered finite bounds")
        self.reset()

    def reset(self):
        self.integral = np.zeros_like(self.lo)

    def __call__(self, state, goal):
        state, goal = np.asarray(state, float), np.asarray(goal, float)
        if (
            state.shape != (2 * len(self.lo),)
            or goal.shape != state.shape
            or not np.isfinite([state, goal]).all()
        ):
            raise ValueError("Expected finite position and velocity for each joint")
        error, velocity = np.split(goal - state, 2)
        delta = self.ki * error * self.dt
        base = self.kp * error + self.kd * velocity + self.integral
        command = base + delta
        pushing = ((command > self.hi) & (delta > 0)) | ((command < self.lo) & (delta < 0))
        self.integral += np.where(pushing, 0, delta)
        return np.clip(command, self.lo, self.hi)


def astar(blocked, start, goal):
    """Shortest four-connected path in row, column order. Empty if disconnected."""
    grid = np.asarray(blocked, dtype=bool)
    start, goal = tuple(start), tuple(goal)

    def valid(cell):
        r, c = cell
        return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and not grid[r, c]

    if grid.ndim != 2 or not valid(start) or not valid(goal):
        raise ValueError("Choose two free cells on a 2D grid")
    parent = {start: None}
    costs = {start: 0}
    queue = [(0, 0, start)]
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost != costs[cell]:
            continue
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        r, c = cell
        for nxt in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if valid(nxt) and cost + 1 < costs.get(nxt, np.inf):
                costs[nxt] = cost + 1
                parent[nxt] = cell
                h = abs(goal[0] - nxt[0]) + abs(goal[1] - nxt[1])
                heapq.heappush(queue, (cost + 1 + h, cost + 1, nxt))
    return []
