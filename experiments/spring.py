"""Passive sprung end effector on a rotary or linear drive."""

import numpy as np
from mujoco import rollout
from .reach_world import mj, hit
from .rotor import P, F, bend


def world(linear, gear):
    joint = 'type="slide" axis="1 0 0"' if linear else 'type="hinge" axis="0 0 1"'
    x = 0 if linear else 1
    length = 0.5 if linear else 1
    return mj.MjModel.from_xml_string(f"""<mujoco>
    <option timestep=".05" gravity="0 0 0"/>
    <default><geom contype="0" conaffinity="0"/></default>
    <worldbody>
    <light pos="0 0 4"/>
    <geom type="plane" size="0 0 .1" pos="0 0 -.28" rgba=".14 .18 .24 1"/>
    <geom name="fruit" type="sphere" size=".105" pos="{x} 0 0" rgba="1 .38 .06 1"/>
    <body>
      <joint name="motor" {joint} damping="1" armature=".05"/>
      <geom type="capsule" fromto="0 0 -.14 {length} 0 -.14" size=".045" mass=".08" rgba=".25 .63 .98 1"/>
      <body>
        <joint {joint} damping=".2" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 {x} .04 0" size=".026" mass=".01" rgba=".85 .83 .37 1"/>
        <geom name="tip" type="sphere" pos="{x} 0 0" size=".105" mass=".02" rgba=".3 .88 .95 1"/>
      </body>
    </body></worldbody>
    <actuator><motor joint="motor" gear="{gear}"/></actuator></mujoco>""")


def contact(linear, target, pos):
    return abs(target - pos) <= 0.21 if linear else hit(target, pos)


class Spring:
    def __init__(self, b, n, linear):
        self.model = world(linear, [5, 7.5][b])
        self.d = mj.MjData(self.model)
        self.state = np.zeros((n, 5))

    def advance(self, u, length, trace=None):
        start = self.state[:, 1:3].sum(1)
        path, _ = rollout.rollout(
            self.model, self.d, self.state, np.repeat(u[:, None, None], length, 1)
        )
        self.state = path[:, -1].copy()
        pos = path[:, :, 1:3].sum(2)
        if trace is not None:
            trace.append(np.diff(pos, axis=1, prepend=start[:, None]))
        return pos[:, -1] - start


class Reachable:
    def __init__(self, b, linear):
        self.linear = linear
        self.pos = {}
        menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
        for c in (0.0, -0.65, 2.5):
            arm = Spring(b, len(menu) + 3, linear)
            arm.state[-3:, 2:] = np.eye(3)
            for u, d in zip(menu.T, (3, 3, 8)):
                arm.advance(np.r_[bend(u, c), np.zeros(3)], d)
            delta = arm.state[:, 1:3].sum(1)
            self.offset = delta[-3:] - [1, 0, 0]
            self.pos[c] = delta[:-3]

    def possible(self, g, state, c, signs):
        target = (g - state[:, 2:] @ self.offset) * signs
        ok = np.zeros(len(target), bool)
        for coeff in np.unique(c):
            m = c == coeff
            ok[m] = contact(self.linear, target[m, None], self.pos[coeff]).any(1)
        return ok


if __name__ == "__main__":
    for linear in (False, True):
        for b in (0, 1):
            bench = Reachable(b, linear)
            for c, pos in bench.pos.items():
                ok = contact(linear, np.linspace(-1, 1, 1001)[:, None], pos)
                print(linear, b, c, ok.mean().round(3), ok.any(1).mean().round(3))
