"""Use integrated feedback in the same controller as the long audit."""

import time
import numpy as np
import torch as t
import mujoco as mj
import mujoco.viewer
from .feedback import LENGTHS, world, restore_all
from .feedback_audit import load_net, closed


class DesktopArm:
    def __init__(self, m, d, v, index):
        self.m, self.d, self.v, self.index = m, d, v, index

    def show(self, phase):
        if not self.v.is_running():
            raise SystemExit
        self.v.set_texts(
            (
                None,
                None,
                f"ATANOR   LIVE    {self.index+1}/24\n{phase}\nMotor command",
                f"\n\n{self.d.ctrl[0]:+.2f}",
            )
        )
        self.v.sync()
        time.sleep(0.06 if phase.startswith("Movement") else 0.35)

    def move(self, a, j):
        for _ in range(LENGTHS[j]):
            self.d.ctrl[0] = a[0]
            mj.mj_step(self.m, self.d)
            mj.mj_forward(self.m, self.d)
            self.show(f"Movement {j+1} / 4")
        return self.d.qpos.copy()


def main():
    models = restore_all(1, 0)
    net = load_net(1, 0, "trace_physical_feedback")
    m = world(0)
    d = mj.MjData(m)
    state = t.zeros(1, 16)
    rng = np.random.default_rng(301000)
    with mujoco.viewer.launch_passive(
        m, d, show_left_ui=False, show_right_ui=False
    ) as v:
        v.cam.distance, v.cam.elevation = 3.6, -78
        for i in range(24):
            goal = rng.uniform(-1, 1, 1)
            mj.mj_resetData(m, d)
            m.actuator_gear[0, 0] = 5.0 if i < 4 or i >= 17 else -5.0
            m.geom("fruit").pos[:2] = np.cos(goal[0]), np.sin(goal[0])
            m.geom("tip").rgba[:] = [0.3, 0.88, 0.95, 1]
            mj.mj_forward(m, d)
            sim = DesktopArm(m, d, v, i)
            sim.show("Glimpse")
            ok, cmd, state = closed(
                models, net, 0, goal, None, state, sim=sim, carry=True
            )
            m.geom("tip").rgba[:] = [0, 1, 0.3, 1] if ok[0] else [1, 0.15, 0.2, 1]
            sim.show("Contact" if ok[0] else "Miss")
            print(i, goal[0], cmd.tolist(), int(ok[0]), flush=True)


if __name__ == "__main__":
    main()
