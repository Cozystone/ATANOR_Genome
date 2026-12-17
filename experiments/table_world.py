"""Three independent pushers and free rigid objects on a shared table."""

import numpy as np
import mujoco as mj


def table():
    parts = []
    motors = []
    for j, color in enumerate([".95 .37 .15", ".98 .72 .18", ".26 .78 .54"]):
        y = (j - 1) * 0.52
        parts.append(f"""
        <body pos="0 {y} .095"><joint name="slide{j}" type="slide" axis="1 0 0" damping="1"/>
        <geom name="hand{j}" type="sphere" size=".07" mass=".077" rgba=".2 .62 .98 1"/></body>
        <body pos=".5 {y} .09"><freejoint/>
        <geom name="object{j}" type="box" size=".08 .08 .08" mass=".08" rgba="{color} 1"/></body>
        """)
        motors.append(f'<motor joint="slide{j}" gear="5"/>')
    return mj.MjModel.from_xml_string(f"""<mujoco>
    <option timestep=".005" integrator="implicitfast"/>
    <worldbody><light pos="0 0 3"/>
    <geom type="box" pos="0 0 -.05" size="1.4 1 .05" rgba=".13 .18 .24 1"/>
    {"".join(parts)}</worldbody><actuator>{"".join(motors)}</actuator></mujoco>""")


class Table:
    def __init__(self):
        self.m = table()
        self.d = mj.MjData(self.m)

    def start(self, side):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[1::8] = side * 0.5
        mj.mj_forward(self.m, self.d)

    def move(self, j, force, count, view=None):
        self.d.ctrl[j] = force
        path = [self.d.qpos[8 * j]]
        for _ in range(count):
            mj.mj_step(self.m, self.d, nstep=10)
            path.append(self.d.qpos[8 * j])
            if view:
                view.sync()
        return np.diff(path)


def check():
    sim = Table()
    for j in range(3):
        for side in (-1, 1):
            for u in (-1, 0, 1):
                for v in (-1, 0, 1):
                    sim.start(np.full(3, side))
                    sim.move(j, 0.13 * u, 3)
                    assert abs(sim.d.qpos[8 * j + 1] - 0.5 * side) < 1e-6
                    sim.move(j, (0.26 - abs(u) * 0.13 * 3 / 11) * v, 11)
                    dx = side * sim.d.qpos[8 * j + 1] - 0.5
                    assert (dx > 0.01) == (v == side), (dx, u, v, side)
    print("54 forks: push iff final effective direction matches, blind balanced .5")


if __name__ == "__main__":
    check()
