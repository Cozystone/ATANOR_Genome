"""Rigid development plants only. No test-body parameters."""

from itertools import product
import numpy as np
from .reach_world import world, mj, rollout, hit
from .rotor import P, F, bend


def family():
    for mass, drag in product((0.5, 1.0, 2.0), repeat=2):
        bank = []
        for lag, b in product((False, True), (0, 1)):
            m = world(b)
            m.dof_armature[0] *= mass
            m.dof_damping[0] *= drag
            mj.mj_setConst(m, mj.MjData(m))
            u = np.repeat(np.eye(3), (3, 3, 8), axis=1)
            if lag:
                u = np.pad(u[:, :-1], ((0, 0), (1, 0)))
            path, _ = rollout.rollout(m, mj.MjData(m), np.zeros((3, 3)), u[..., None])
            bank.append(path[:, :, 1])
        yield bank


if __name__ == "__main__":
    menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    targets = np.linspace(-1, 1, 1001)
    for i, bank in enumerate(family()):
        ok = [
            hit(targets[:, None], bend(menu, c) @ q[:, -1])
            for q in bank
            for c in (-0.5, 0, 1.5)
        ]
        print(i, round(min(row.any(1).mean() for row in ok), 3), round(np.mean(ok), 3))
