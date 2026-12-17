"""Directional actuator stress test. The controller never receives curvature."""

import numpy as np
from .rotor import Rotor, bend, P, F, hit


def drive(u, c, asymmetric):
    if asymmetric:
        c = np.where((u < 0) & (c != 0), np.where(c < 0, 2.5, -0.65), c)
    return bend(u, c)


def check():
    menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    goals = np.linspace(-1, 1, 1001)
    for body in range(2):
        for c in [-0.65, 2.5]:
            arm = Rotor(body, len(menu) + 1)
            arm.state[-1, 2] = 1
            for cmd, d in zip(menu.T, (3, 3, 8)):
                arm.advance(np.r_[drive(cmd, c, True), 0], d)
            for v in [-1, 0, 1]:
                pos = arm.state[:-1, 1] + v * arm.state[-1, 1]
                success = hit(goals[:, None], pos)
                print(body, c, v, success.mean().round(4), success.any(1).mean())
                print("far", success[abs(goals) > 0.55].any(1).mean().round(4))


if __name__ == "__main__":
    check()


class Ceiling:
    """Exact discrete action ceiling via linearity after actuator distortion."""

    def __init__(self, body, asymmetric):
        menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
        self.positions = {}
        for c in (-0.65, 0.0, 2.5):
            arm = Rotor(body, len(menu) + 1)
            arm.state[-1, 2] = 1
            for cmd, d in zip(menu.T, (3, 3, 8)):
                arm.advance(np.r_[drive(cmd, c, asymmetric), 0], d)
            self.positions[c] = np.sort(arm.state[:-1, 1])
            self.inertia = arm.state[-1, 1]

    def possible(self, g, v, c, signs):
        target = (g - self.inertia * v) * signs
        ok = np.zeros(len(g), dtype=bool)
        for coeff, pos in self.positions.items():
            mask = c == coeff
            x = target[mask]
            assert np.all(abs(x) + abs(pos).max() < np.pi)
            j = np.searchsorted(pos, x)
            ok[mask] = hit(x, pos[j.clip(max=len(pos) - 1)]) | hit(
                x, pos[(j - 1).clip(min=0)]
            )
        return ok
