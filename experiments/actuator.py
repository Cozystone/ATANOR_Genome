"""Static nonlinear actuator upstream of the original MuJoCo rotor."""

import numpy as np
from .picture_run import grid, P, F, hit
from .reach_world import world, mj


def bend(u, c):
    a = np.abs(u) / P[-1]
    return u * (1 + c) / (1 + c * a)


def check():
    cmds = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    g = np.linspace(-1, 1, 1001)
    for b, q in enumerate(grid()):
        m = world(b)
        d = mj.MjData(m)
        for c in [-0.65, 0, 2.5]:
            y = bend(cmds, c)
            pos = y @ q[:, -1]
            ok = hit(g[:, None], pos)
            for row, p in zip(y, pos):
                mj.mj_resetData(m, d)
                for u, n in zip(row, [3, 3, 8]):
                    d.ctrl[:] = u
                    mj.mj_step(m, d, nstep=n)
                assert abs(d.qpos[0] - p) < 1e-10
            print(b, c, ok.mean(), ok.any(1).mean(), ok[abs(g) > 0.55].any(1).mean())


if __name__ == "__main__":
    check()
