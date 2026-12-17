"""Native closed-loop demo of the seven-step challenge, no precomputed actions."""

import numpy as np
import torch as t
import mujoco as mj
import mujoco.viewer
from .live_arm import episode
from .motifs_test import Moments, Feedback, primitive
from .temporal import Motor, restore_all, encode, LIVE
from .continuity import world


@t.no_grad()
def main():
    models = restore_all(1, 0)
    model = Motor()
    model.load_state_dict(t.load(LIVE.parent / "motifs_1_0.pt", weights_only=True))
    state = t.zeros(1, 1, 16)
    old = t.zeros(1, 16)
    corr, moments = Feedback(1), Moments(1)
    m = world(0)
    d = mj.MjData(m)
    rng = np.random.default_rng(511000)
    signs = primitive(7)[rng.integers(126)]
    import time

    with mujoco.viewer.launch_passive(
        m, d, show_left_ui=False, show_right_ui=False
    ) as v:
        v.cam.distance, v.cam.elevation = 3.6, -78

        def show(phase, first, blank):
            if not v.is_running():
                raise SystemExit
            v.set_texts(
                (
                    None,
                    None,
                    f"ATANOR    LIVE     {i+1}/32\n{phase}\nPredicted response\nFirst command",
                    f"\n\n{k.item():+.2f}\n{first:+.2f}",
                )
            )
            v.sync()
            time.sleep(0.05 if phase.startswith("MOVE") else 0.25)

        for i in range(32):
            m.actuator_gear[0, 0] = signs[i % 7] * 5.0
            k = model.effect(state[0]) + corr.read(state[0])
            old, ok, events = episode(
                *models,
                old,
                m,
                d,
                rng.uniform(-1, 1),
                show,
                lambda h: model.choose(h, moments.modal(k))[0],
            )
            x = t.tensor(events[None], dtype=t.float)
            corr.update(state[0], k, x[:, 0], True)
            moments.update(x[:, 0])
            state = model.cell(encode(x)[:, None], state)[1]
            print(i, k.item(), events[0, 0], int(ok), flush=True)


if __name__ == "__main__":
    main()
