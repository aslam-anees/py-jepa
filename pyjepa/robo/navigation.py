"""Plan in (row, column) cells using world-frame XY range measurements."""

import numpy as np


def _line(a, b):
    """Grid traversal between cell centers, including both cells at corner ties."""
    r, c = a
    dr, dc = b[0] - r, b[1] - c
    sr, sc = int(np.sign(dr)), int(np.sign(dc))
    nr, nc = abs(dr), abs(dc)
    i = j = 0
    yield r, c
    while i < nr or j < nc:
        diff = (2 * i + 1) * nc - (2 * j + 1) * nr
        if diff == 0:
            yield r + sr, c
            yield r, c + sc
        if diff <= 0:
            r += sr
            i += 1
        if diff >= 0:
            c += sc
            j += 1
        yield r, c


class OccupancyGrid:
    """Log-odds grid. Origin is the world XY corner of cell (0,0)."""

    def __init__(self, shape, resolution, *, origin=(0.0, 0.0)):
        self.origin = np.asarray(origin, float).copy()
        if (
            len(shape) != 2
            or min(shape) < 1
            or not 0 < resolution < np.inf
            or self.origin.shape != (2,)
            or not np.isfinite(self.origin).all()
        ):
            raise ValueError("Use positive grid dimensions, resolution and a finite XY origin")
        self.resolution = resolution
        self.log_odds = np.zeros(shape, np.float32)
        self.observed = np.zeros(shape, bool)

    def cell(self, xy):
        point = np.asarray(xy, float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("Expected a finite XY pair")
        return tuple(np.floor((point - self.origin) / self.resolution).astype(int)[::-1])

    def _inside(self, cell):
        return all(0 <= v < n for v, n in zip(cell, self.log_odds.shape))

    def update(self, xy, angles, ranges, *, max_range):
        """Fuse one scan. Infinite or maximum readings clear space, NaNs are ignored."""
        angles, ranges = np.asarray(angles, float), np.asarray(ranges, float)
        start = self.cell(xy)
        if (
            not self._inside(start)
            or not 0 < max_range < np.inf
            or angles.ndim != 1
            or angles.shape != ranges.shape
            or not np.isfinite(angles).all()
        ):
            raise ValueError("Use an in-map origin, matching angle and range vectors and positive max_range")
        free, hits = set(), set()
        for theta, distance in zip(angles, ranges):
            if not distance > 0:
                continue
            end = self.cell(
                np.asarray(xy) + min(distance, max_range) * np.array([np.cos(theta), np.sin(theta)])
            )
            if distance < max_range and self._inside(end):
                hits.add(end)
            for cell in _line(start, end):
                if not self._inside(cell):
                    break
                free.add(cell)
        for cells, delta in ((free - hits, -0.4), (hits, 0.85)):
            if cells:
                index = tuple(np.asarray(list(cells)).T)
                self.observed[index] = True
                self.log_odds[index] = np.clip(self.log_odds[index] + delta, -5, 5)

    def blocked(self, *, radius=0.0, unknown=True):
        """Inflate occupied cells by a disk in world units. Unknown cells block by default."""
        if not 0 <= radius < np.inf:
            raise ValueError("Expected a finite nonnegative radius")
        mask = self.log_odds > 0
        if unknown:
            mask |= ~self.observed
        if radius == 0:
            return mask
        n = int(np.ceil(radius / self.resolution))
        h, w = mask.shape
        if 2 * n >= min(h, w):
            return np.ones_like(mask)
        pad = np.pad(mask, n, constant_values=True)
        for dr in range(-n, n + 1):
            for dc in range(-n, n + 1):
                if dr * dr + dc * dc <= n * n:
                    mask |= pad[n + dr : n + dr + h, n + dc : n + dc + w]
        return mask


def rrt(blocked, start, goal, *, step=5, iterations=2000, seed=0):
    """Seeded RRT. Return collision-checked waypoints or [] on budget exhaustion."""
    grid = np.asarray(blocked, bool)
    start, goal = tuple(start), tuple(goal)
    if grid.ndim != 2 or not isinstance(step, int) or step < 1 or iterations < 1:
        raise ValueError("Expected a 2D grid and positive integer step and iterations")
    for cell in (start, goal):
        if (
            len(cell) != 2
            or any(not isinstance(x, (int, np.integer)) or not 0 <= x < n for x, n in zip(cell, grid.shape))
            or grid[cell]
        ):
            raise ValueError("Choose free start and goal cells")

    def clear(a, b):
        return not any(grid[c] for c in _line(a, b))

    if clear(start, goal):
        return [start] if start == goal else [start, goal]
    rng = np.random.default_rng(seed)
    parents = {start: None}
    nodes = np.empty((iterations + 1, 2), dtype=int)
    nodes[0] = start
    for _ in range(iterations):
        target = np.asarray(goal) if rng.random() < 0.15 else rng.integers(grid.shape)
        points = nodes[: len(parents)]
        delta = target - points
        d2 = np.sum(delta**2, axis=1)
        i = int(d2.argmin())
        if d2[i] == 0:
            continue
        near = tuple(points[i])
        new = tuple(points[i] + np.rint(delta[i] * min(1.0, step / np.sqrt(d2[i]))).astype(int))
        if new in parents or not clear(near, new):
            continue
        nodes[len(parents)] = new
        parents[new] = near
        if clear(new, goal):
            path = [] if new == goal else [goal]
            while new is not None:
                path.append(new)
                new = parents[new]
            return path[::-1]
    return []
