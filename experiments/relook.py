"""Paired visual interventions. No hypothetical outcome reaches the live agent."""

from copy import copy
import numpy as np
import torch as t
from .rotor import Rotor, P, F
from .spring import Spring, contact
from .asymmetric import drive
from .picture_run import choose, frames


def targets(g):
    return np.stack([0.75 * g - 0.25, 0.75 * g + 0.25, g])


class Relook:
    def __init__(self, b, spring, linear):
        self.arm = Spring(b, 1, linear) if spring else Rotor(b, 1)
        self.remap = None
        self.spring = spring
        self.linear = linear
        d = self.arm.state.shape[1]
        self.arm.state = np.eye(d)[1:]
        for j, length in enumerate((3, 8)):
            self.arm.advance(np.zeros(d - 1), length)
        self.free = self.tip()
        self.arm.state = np.zeros((2, d))
        for u, length in zip(np.eye(2), (3, 8)):
            self.arm.advance(u, length)
        self.response = self.tip()

    def tip(self):
        return self.arm.state[:, 1:3].sum(1) if self.spring else self.arm.state[:, 1]

    def possible(self, state, c, s):
        u = (
            np.stack(np.meshgrid(P, F), -1)
            .reshape(-1, 2)
            .astype(np.float32)
            .astype(float)
        )
        return (state[:, 1:] @ self.free)[:, None] + s[:, None] * (
            drive(u[None], c[:, None, None], False) @ self.response
        )

    def run(self, model, f, g, seed, start, state, hist, c, s):
        n = len(g)
        goals = targets(g)
        travel = hist[n : 2 * n, 1:2]
        camera = goals if self.remap is None else goals - travel.numpy().T
        views = []
        with t.random.fork_rng(devices=[0]):
            for goal in camera:
                t.cuda.default_generators[0].manual_seed(seed)
                img = frames(f.cuda(), t.tensor(goal, device="cuda"), True)
                views.append(model.eye(t.nn.functional.avg_pool2d(img, 8)).cpu())
        h = t.cat(views)
        origin = start[:, 1:3].sum(1) if self.spring else start[:, 1]
        options = self.possible(state, c, s)
        if self.remap is None:
            return (
                origin + goals,
                self.finish(model, h, hist, state, c, s, options),
                options,
            )
        variants = [
            h,
            self.remap(h, travel.repeat(3, 1)),
            self.remap(h, travel.roll(2, 0).repeat(3, 1)),
        ]
        return [
            (origin + goals, self.finish(model, x, hist, state, c, s, options), options)
            for x in variants
        ]

    def finish(self, model, h, hist, state, c, s, options):
        n = len(state)
        brain = copy(model)
        brain.context = model.context[n : 2 * n].repeat(3, 1)
        past = hist[n : 2 * n].repeat(3, 1)
        self.arm.state = np.tile(state, (3, 1))
        for j, menu, duration in [(1, P, 3), (2, F, 8)]:
            u = choose(brain, h, j, past, menu)
            raw = drive(u[:, 0].numpy().astype(float), np.tile(c, 3), False) * np.tile(
                s, 3
            )
            z = self.arm.advance(raw, duration)
            past = t.cat([past, u, t.tensor(z).float()[:, None]], 1)
        pos = self.tip().reshape(3, n)
        err = np.abs(pos[:, :, None] - options).min(2)
        assert err.max() < 1e-6
        return pos

    def score(self, trial, original):
        if self.remap is not None:
            return [self.counts(x, original) for x in trial]
        return self.counts(trial, original)

    def counts(self, trial, original):
        goals, pos, options = trial
        hit = lambda a, b: contact(self.linear, a, b)
        ok = hit(goals, pos)
        possible = hit(goals[:, :, None], options).any(2)
        assert (possible | ~ok).all()
        stale = hit(goals[:2], original)
        assert not stale.all(0).any()
        return [
            len(original),
            int(possible[:2].all(0).sum()),
            int(ok[:2].all(0).sum()),
            int(ok[:2].sum()),
            int(stale.sum()),
            int(hit(goals[:2], pos[1::-1]).sum()),
            int(ok[2].sum()),
            int(hit(goals[2], original).sum()),
        ]
