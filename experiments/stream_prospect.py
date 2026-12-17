"""Estimate the sensory antecedents of changes in bodily integrity."""

import numpy as np


class Prospect:
    def __init__(self, model, mode):
        self.model = model
        self.mode = mode
        self.error = None
        self.mass = np.ones(2)
        self.s = np.zeros((2, 69))
        self.ss = np.ones_like(self.s)

    def score(self, z):
        mu = self.s / self.mass[:, None]
        var = self.ss / self.mass[:, None] - mu * mu
        if self.error is not None:
            var += self.error / self.count
        logp = -0.5 * ((z**2) @ (1 / var).T - 2 * z @ (mu / var).T)
        return logp[:, 1] - logp[:, 0]

    def decide(self, x):
        rng = self.model.rng
        u = rng.uniform(-1, 1, 16)
        pred = self.model.predict(x, u)[:, :69]
        if self.mode in ("slow", "peak", "joint", "scrambled"):
            pred -= u[:, None] * self.model.fast[:69]
        if hasattr(self, "future") and not getattr(self, "no_future", False):
            pred += self.model.features(x, u) @ self.future
        q = self.score(x + pred)
        if self.mode in ("shuffle", "scrambled"):
            q = np.roll(q, len(u) // 2)
        if self.mode == "peak":
            return float(u[q.argmax()])
        if self.mode == "random":
            q.fill(0)
        return float(u[(q + rng.gumbel(size=len(u))).argmax()])

    def update(self, x, u, y):
        if self.error is not None:
            e = y - x - self.model.predict(x, u)[0, :69]
            self.error += e * e
            self.count += 1
        self.model.update(x, u, y)
        whole = (1 - float(x[-2])) ** 2 - (1 - float(y[-2])) ** 2
        weights = np.array([1.0, max(0.0, whole)])
        self.mass += weights
        self.s += weights[:, None] * x
        self.ss += weights[:, None] * (x * x)


class Joint(Prospect):
    def __init__(self, model, mode):
        super().__init__(model, mode)
        self.prec = np.stack([np.eye(69), np.eye(69)])

    def score(self, z):
        mu = self.s / self.mass[:, None]
        diff = z[None] - mu[:, None]
        logp = -0.5 * self.mass[:, None] * ((diff @ self.prec) * diff).sum(-1)
        return logp[1] - logp[0]

    def update(self, x, u, y):
        whole = (1 - float(x[-2])) ** 2 - (1 - float(y[-2])) ** 2
        weights = np.array([1.0, max(0.0, whole)])
        delta = x - self.s / self.mass[:, None]
        r = weights * self.mass / (self.mass + weights)
        k = (self.prec @ delta[..., None])[..., 0]
        self.prec -= (k[:, :, None] * k[:, None]) * (r / (1 + r * (delta * k).sum(-1)))[
            :, None, None
        ]
        super().update(x, u, y)


class Context(Prospect):
    def __init__(self, model):
        super().__init__(model, "slow")
        self.h = np.zeros(69)
        self.p = np.eye(70)
        self.map = np.zeros((70, 69))
        self.direction = 1.0

    def score(self, z):
        mu = self.s / self.mass[:, None]
        var = self.ss / self.mass[:, None] - mu * mu
        center = np.append(self.h * self.direction, 1.0) @ self.map
        mu[1] = center
        logp = -0.5 * ((z**2) @ (1 / var).T - 2 * z @ (mu / var).T)
        return logp[:, 1] - logp[:, 0]

    def update(self, x, u, y):
        whole = (1 - float(x[-2])) ** 2 - (1 - float(y[-2])) ** 2
        state = np.append(self.h, 1.0)
        k = self.p @ state
        gain = max(0.0, whole) * k / (1 + max(0.0, whole) * state @ k)
        self.p -= np.outer(gain, k)
        self.map += np.outer(gain, x - state @ self.map)
        self.h += whole * (x - self.s[0] / self.mass[0])
        super().update(x, u, y)


class Further(Context):
    def __init__(self, model):
        super().__init__(model)
        self.future = np.zeros((len(model.w), 69))
        self.metric = np.eye(len(model.w))
        self.elig = None

    def update(self, x, u, y):
        if self.elig is not None:
            f = self.elig
            k = self.metric @ f
            gain = k / (1 + f @ k)
            self.future += np.outer(gain, y - x - f @ self.future)
            self.metric -= np.outer(gain, k)
        self.elig = self.model.features(x, u)[0]
        super().update(x, u, y)


class Aligned(Context):
    def __init__(self, model):
        super().__init__(model)
        self.previous = None

    def update(self, x, u, y):
        now = x + self.model.predict(x, u)[0, :69] - u * self.model.fast[:69]
        self.model.update(x, u, y)
        whole = (1 - float(x[-2])) ** 2 - (1 - float(y[-2])) ** 2
        if self.previous is not None:
            z = self.previous
            state = np.append(self.h, 1.0)
            k = self.p @ state
            gain = max(0.0, whole) * k / (1 + max(0.0, whole) * state @ k)
            self.p -= np.outer(gain, k)
            self.map += np.outer(gain, z - state @ self.map)
            weights = np.array([1.0, max(0.0, whole)])
            self.mass += weights
            self.s += weights[:, None] * z
            self.ss += weights[:, None] * (z * z)
        self.h += whole * (x - self.s[0] / self.mass[0])
        self.previous = now
