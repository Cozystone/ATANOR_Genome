"""One simulator tick of transport latency. Diagnostics never feed the policy."""

import numpy as np
from .rotor import Rotor, P, F, bend, hit


class Delayed:
    def __init__(self, body):
        # Responses to previous command, three new pulses, initial velocity.
        arm = Rotor(body, 5)
        arm.state[-1, 2] = 1
        for pulse, d in zip(np.eye(5)[:4], (1, 3, 3, 7)):
            arm.advance(pulse, d)
        self.q = arm.state[:, 1]
        self.menu = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1).reshape(-1, 3)

    def scores(self, g, v, previous, c, sign, u):
        # Maximum over the unexecuted suffix after zero to three decisions.
        goal = (g - v * self.q[4] - previous * self.q[0]) * sign
        out = np.zeros((len(g), 4), bool)
        for coeff in np.unique(c):
            m = c == coeff
            pos = bend(self.menu, coeff) @ self.q[1:4]
            ok = hit(goal[m, None], pos)
            out[m, 0] = ok.any(1)
            for j in range(3):
                ok &= np.isclose(self.menu[:, j], u[m, j, None])
                out[m, j + 1] = ok.any(1)
        return out


if __name__ == "__main__":
    for b in (0, 1):
        d = Delayed(b)
        goals = np.linspace(-1, 1, 1001)
        for c in (-0.65, 2.5):
            pos = bend(d.menu, c) @ d.q[1:4]
            ok = hit(goals[:, None], pos)
            print(b, c, ok.mean(), ok.any(1).mean(), d.q)
