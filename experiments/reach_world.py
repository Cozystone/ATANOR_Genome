"""A rotary effector. Sight is a simulated retinal strip, not RGB camera footage."""

import json
from pathlib import Path
import numpy as np
import mujoco as mj
from mujoco import rollout

XML = """<mujoco><option timestep=".05" gravity="0 0 0"/>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody>
<light pos="0 0 3"/>
<geom type="cylinder" size="1.35 .02" pos="0 0 -.1" rgba=".1 .15 .21 1"/>
<geom name="fruit" type="sphere" size=".105" pos="1 0 0" rgba="1 .38 .06 1"/>
<body><joint name="rotor" type="hinge" damping="1" armature=".05"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size=".035" mass=".08" rgba=".25 .63 .98 1"/>
<geom name="tip" type="sphere" size=".105" pos="1 0 0" mass=".02" rgba=".3 .88 .95 1"/>
</body></worldbody>
<actuator><motor joint="rotor"/></actuator></mujoco>"""
ACTIONS = np.linspace(-1, 1, 19)
LIVE = Path("runs/reach.json")


def world(body):
    model = mj.MjModel.from_xml_string(XML)
    model.actuator_gear[0, 0] = [5.0, 7.5][body]
    return model


def trials(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, n), rng.choice([-0.45, 0.45], (n, 2))


def dynamics(model, pulses, actions):
    # MuJoCo is linear here. Evaluate its impulse responses once per body.
    u = np.repeat(np.eye(3), [3, 3, 8], axis=1)
    states, _ = rollout.rollout(model, mj.MjData(model), np.zeros((3, 3)), u[..., None])
    return np.column_stack((pulses, actions)) @ states[:, :, 1]


def hit(goal, q):
    # Sphere intersection at closure, no contact dynamics before closure.
    return 2 * np.abs(np.sin((goal - q) / 2)) <= 0.21


def check():
    for body in range(2):
        m = world(body)
        g, p = trials(256, 800 + body)
        q = dynamics(m, p, np.zeros(len(g)))
        scale = dynamics(m, np.zeros_like(p), np.ones(len(g)))[:, -1]
        estimate = q[:, 5] + 8 * (q[:, 5] - q[:, 4])
        for name, x in [
            ("oracle", g - q[:, -1]),
            ("blind", -q[:, -1]),
            ("static", g),
            ("velocity", g - estimate),
        ]:
            a = ACTIONS[np.abs(x[:, None] / scale[:, None] - ACTIONS).argmin(1)]
            path = dynamics(m, p, a)
            ok = hit(g, path[:, -1])
            print(body, name, ok.mean())
            d = mj.MjData(m)
            for i in range(len(g)):
                mj.mj_resetData(m, d)
                m.geom("fruit").pos[:2] = np.cos(g[i]), np.sin(g[i])
                for command, count in zip([*p[i], a[i]], [3, 3, 8]):
                    d.ctrl[:] = command
                    mj.mj_step(m, d, nstep=count)
                mj.mj_forward(m, d)
                assert abs(d.qpos[0] - path[i, -1]) < 1e-10
                assert (
                    mj.mj_geomDistance(
                        m, d, m.geom("fruit").id, m.geom("tip").id, 2, None
                    )
                    <= 0
                ) == ok[i]


def view(spring=False,linear=False):
    import mujoco.viewer as viewer
    import time

    if spring:
        from .spring import world as sprung,contact
        m=sprung(linear,5)
        live=LIVE.with_name("slide.json" if linear else "spring.json")
    else:
        m=world(0)
        live=LIVE
    d=mj.MjData(m)
    last=live.read_text() if live.exists() else None
    with viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation = 3.6, -78
        while v.is_running():
            try:
                raw = live.read_text()
                if raw == last:
                    time.sleep(0.08)
                    v.sync()
                    continue
                gear, goal, commands, *load = json.loads(raw)
            except (OSError, ValueError):
                time.sleep(0.08)
                continue
            last = raw
            with v.lock():
                mj.mj_resetData(m, d)
                m.actuator_gear[0, 0] = gear
                m.opt.gravity[0] = load[0] if load else 0
                if len(load)==2 and isinstance(load[1],list):
                    if spring:
                        d.time=load[1][0]
                        d.qpos[:]=load[1][1:3]
                        d.qvel[:]=load[1][3:]
                    else:
                        d.time,d.qpos[0],d.qvel[0]=load[1]
                m.geom("fruit").pos[:2] = np.cos(goal), np.sin(goal)
                if linear:
                    m.geom("fruit").pos[:2]=goal,0
                    v.cam.lookat[0]=d.qpos.sum()
                m.geom("tip").rgba[:] = [0.3, 0.88, 0.95, 1]
                mj.mj_forward(m, d)
            v.sync()
            time.sleep(0.2)
            for a in np.repeat(
                commands, 1 if len(commands)==14 else [1, 2, 3, 8] if len(commands) == 4 else [3, 3, 8]
            ):
                if not v.is_running():
                    return
                with v.lock():
                    d.ctrl[:] = a
                    mj.mj_step(m, d)
                    mj.mj_forward(m, d)
                v.sync()
                time.sleep(0.05)
            with v.lock():
                m.geom("tip").rgba[:] = (
                    [0, 1, 0.3, 1] if (contact(linear,goal,d.qpos.sum()) if spring else hit(goal,d.qpos[0])) else [1, 0.15, 0.2, 1]
                )
            v.sync()
            time.sleep(0.35)


if __name__ == "__main__":
    import sys

    view("--spring" in sys.argv,"--linear" in sys.argv) if "--view" in sys.argv else check()
