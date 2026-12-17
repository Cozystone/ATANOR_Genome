"""Live closed loop. Each choice waits for MuJoCo feedback from the last one."""

import time
import numpy as np
import torch as t
import mujoco as mj
from .continuity import build, restore, advance, scene, world, LIVE, P, F
from .polarity import pick


@t.no_grad()
def episode(
    n, head, stream, state, model, data, target, show=lambda *args: None, choose=None
):
    mj.mj_resetData(model, data)
    model.geom("fruit").pos[:2] = np.cos(target), np.sin(target)
    model.geom("tip").rgba[:] = [0.3, 0.88, 0.95, 1]
    mj.mj_forward(model, data)
    x = scene(np.array([target]))
    h = n.core(x[:, :1])[1][0]
    options = t.tensor(P).float()[None]
    prior = head(
        t.cat((h[:, None].expand(-1, len(P), -1), options[:, :, None]), 2)
    ).squeeze(-1)
    scores = prior + stream(h, options, state, prior)
    first = P[scores.argmax().item()] if choose is None else choose(h)
    blank = P[prior.argmax().item()]
    show("GLIMPSE", first, blank)
    events = []
    for j, length in enumerate((3, 3, 8)):
        if j == 0:
            u = first
        if j == 1:
            u = pick(head, n.core(x[:, :2])[1][0], x)[0]
        if j == 2:
            u = F[n(x, t.tensor(F).float()[None])[0].argmax().item()]
        start = data.qpos[0]
        for _ in range(length):
            data.ctrl[0] = u
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            show(f"MOVE {j+1} / 3", first, blank)
        events.append([u, data.qpos[0] - start])
        if j < 2:
            x[0, j + 1, 17:] = t.tensor(events[-1])
    ok = (
        mj.mj_geomDistance(
            model, data, model.geom("fruit").id, model.geom("tip").id, 2, None
        )
        <= 0
    )
    model.geom("tip").rgba[:] = [0, 1, 0.3, 1] if ok else [1, 0.15, 0.2, 1]
    show("CONTACT" if ok else "MISS", first, blank)
    return (
        advance(stream, state, t.tensor([events], dtype=t.float)),
        ok,
        np.array(events),
    )


def main():
    import mujoco.viewer as viewer

    n, head = restore(1, 0)
    stream = build("aware")
    stream.load_state_dict(t.load(LIVE.parent / "aware_1_0.pt", weights_only=True))
    m = world(0)
    d = mj.MjData(m)
    state = t.zeros(1, 16)
    rng = np.random.default_rng(194201)
    with viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation = 3.6, -78

        def show(phase, first, blank):
            if not v.is_running():
                raise SystemExit
            v.set_texts(
                (
                    None,
                    None,
                    f"ATANOR    LIVE    {i+1:02d} / 48\n{phase}\nFirst command\nWithout history",
                    f"\n\n{first:+.2f}\n{blank:+.2f}",
                )
            )
            v.sync()
            time.sleep(0.065 if phase.startswith("MOVE") else 0.5)

        for i in range(48):
            if i % 4 == 0:
                target = rng.uniform(-1, 1)
            m.actuator_gear[0, 0] = [5.0, 7.5][(i // 8) % 2] * (-1 if i % 4 >= 2 else 1)
            state, ok, events = episode(n, head, stream, state, m, d, target, show)
            print(i, target, m.actuator_gear[0, 0], events[0, 0], int(ok), flush=True)


if __name__ == "__main__":
    main()
