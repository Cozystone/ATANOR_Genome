"""Online sensory prediction from individual executed motor commands."""

import numpy as np


class Learner:
    def __init__(self, seed, linear=False, quadratic=False):
        self.energy = np.ones(2415) if quadratic == "metric" else None
        self.linear = linear
        self.quad = None
        self.avg = None
        if quadratic:
            self.indices = np.triu_indices(69)
            self.quad = np.zeros((len(self.indices[0]), 70), dtype=np.float32)

        self.rng = np.random.default_rng(seed)
        self.w = np.zeros((210 + int(linear), 70))
        self.aw = np.zeros_like(self.w) if quadratic == "joint" else None
        if quadratic in ("mean", "joint"):
            self.avg = np.zeros_like(self.quad)
        self.p = np.eye(len(self.w))
        self.n = 0
        self.fast = None

    def features(self, x, u):
        # Independent Cayley planes (x_i,0), plus a direct linear path.
        u = np.atleast_1d(u).astype(float)[:, None]
        v = np.append(x, 1.0)
        a = (1 - u * u) / (1 + u * u)
        b = 2 * u / (1 + u * u)
        f = np.hstack((np.broadcast_to(v, (len(u), len(v))), a * v, b * v))
        return np.hstack((f, u)) if self.linear else f

    def predict(self, x, u):
        y = self.features(x, u) @ (self.w if self.aw is None else self.aw)
        if self.fast is not None:
            y += np.atleast_1d(u)[:, None] * self.fast
        if self.quad is not None:
            i, j = self.indices
            y += (x[i] * x[j]) @ (self.quad if self.avg is None else self.avg)
        return y

    def decide(self, x):
        u = self.rng.uniform(-1, 1, 16)
        f = self.features(x, u)
        q = f @ (self.w if self.aw is None else self.aw)[:, -1]
        if self.fast is not None:
            q += u * self.fast[-1]
        # Randomized least squares: sample a plausible forecast.
        sd = np.sqrt(np.maximum(0, ((f @ self.p) * f).sum(1)))
        return float(u[np.argmax(q + sd * self.rng.normal(size=len(u)))])

    def update(self, x, u, y, slow=True):
        f = self.features(x, u)[0]
        k = self.p @ f
        gain = k / (1 + f @ k)

        whole = (1 - x[-2]) ** 2 - (1 - y[-2]) ** 2
        target = np.append(y - x, whole)
        err = target - f @ self.w
        if self.fast is not None:
            err -= u * self.fast
        if self.quad is not None:
            i, j = self.indices
            pair = x[i] * x[j]
            err -= pair @ self.quad
            if slow:
                if self.energy is not None:
                    d = pair / self.energy
                    norm = 1 + f @ k + pair @ d
                    self.quad += np.outer(d / norm, err)
                    gain = k / norm
                    self.energy += pair * pair
                else:
                    self.quad += np.outer(
                        pair, err.astype(np.float32) / (1 + pair @ pair)
                    )
        if self.fast is not None:
            self.fast += u * err / (1 + u * u)
        if slow:
            self.p -= np.outer(gain, k)
            self.w += np.outer(gain, err)
        self.n += 1
        if self.avg is not None and slow:
            if self.aw is not None:
                self.aw += (self.w - self.aw) / self.n
            self.avg += (self.quad - self.avg) / self.n
