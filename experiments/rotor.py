"""Uninterrupted MuJoCo state, with targets specified relative to the current arm."""

import numpy as np
from mujoco import rollout
from .reach_world import world, mj, hit
from .actuator import P, F, bend


class Rotor:
    def __init__(self, b, n):
        self.model = world(b)
        self.d = mj.MjData(self.model)
        self.state = np.zeros((n, 3))

    def advance(self, u, length, trace=None):
        start = self.state[:, 1].copy()
        controls = np.repeat(u[:, None, None], length, 1)
        path, _ = rollout.rollout(self.model, self.d, self.state, controls)
        if trace is not None:
            trace.append(np.diff(path[:, :, 1], axis=1, prepend=start[:, None]))
        self.state = path[:, -1].copy()
        return self.state[:, 1] - start


def check():
    r = np.random.default_rng(712)
    for b in (0, 1):
        n = 256
        arm = Rotor(b, n)
        m = world(b)
        d = mj.MjData(m)
        cmds = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
        for c in [-0.65, 0, 2.5]:
            start = arm.state.copy()
            g = r.uniform(-1, 1, n)
            indices = r.integers(len(cmds), size=n)
            u = bend(cmds, c)
            for j, duration in enumerate([3, 3, 8]):
                arm.advance(u[indices, j], duration)
                d.ctrl[:] = u[indices[0], j]
                mj.mj_step(m, d, nstep=duration)
                np.testing.assert_allclose(
                    arm.state[0], [d.time, d.qpos[0], d.qvel[0]], atol=1e-10
                )
            template = Rotor(b, len(cmds) + 1)
            template.state[-1, 2] = 1.0
            for j, duration in enumerate([3, 3, 8]):
                template.advance(np.r_[u[:, j], 0.0], duration)
            pos = template.state[:-1, 1] + start[:, 2, None] * template.state[-1, 1]
            np.testing.assert_allclose(
                pos[np.arange(n), indices], arm.state[:, 1] - start[:, 1], atol=1e-10
            )
            h = hit(g[:, None], pos)
            print(b, c, h.mean(), h.any(1).mean(), abs(start[:, 2]).mean())


if __name__ == "__main__":
    check()
