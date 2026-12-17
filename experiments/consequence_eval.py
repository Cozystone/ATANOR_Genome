"""Original ContactWorld only. No hidden variables enter the network."""

import json, sys, time
from pathlib import Path
import torch as t
from .consequence import Consequence, torque
from .contact_world.world import ContactWorld, REGIMES, MODEL
from .contact_world.evaluator import tally, pool


@t.no_grad()
def life(m, seed, regime, clear=False, live=False):
    w = ContactWorld(regime)
    sense, body, done = w.reset(seed)
    h = t.zeros(1, 1, 16)
    a = t.arange(33)
    view = None
    if live:
        import mujoco.viewer

        view = mujoco.viewer.launch_passive(
            MODEL, w.data, show_left_ui=False, show_right_ui=False
        )
        view.cam.distance = 3.8
        view.cam.elevation = -65
    try:
        while not done:
            z = m.sense(t.tensor(sense[:64]).reshape(2, 32), a)
            s = t.full((33,), float(body[0]))
            i = m.predict(h[0].expand(33, -1), z, s)[:, 0].argmax().item()
            light = 1.0
            for j in range(32):
                sense, body, done = w.step(torque(i, j))
                if done:
                    break
                light = min(light, float(sense[64]))
                if view and view.is_running():
                    view.sync()
                    time.sleep(0.012)
            if not done and not clear:
                obs = m.trace(
                    z[i], a[i], s[i], t.tensor(body[0]) - s[i], t.tensor(light)
                )
                _, h = m.cell(obs.reshape(1, 1, -1), h)
    finally:
        if view:
            view.close()
    return tally(w)


def run(seed, name, live):
    m = Consequence(seed)
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    result = {}
    for clear in (False, True):
        rows = {}
        for regime in REGIMES:
            r = pool(
                [
                    life(
                        m,
                        720000 + i,
                        regime,
                        clear,
                        live and not clear and regime == "volatile" and i == 0,
                    )
                    for i in range(32)
                ]
            )
            rows[regime] = r
            print(
                seed,
                clear,
                regime,
                [r[k] for k in ("died", "good", "bad", "checks", "gained_per_life")],
                flush=True,
            )
        result["clear" if clear else "intact"] = rows
    folder = Path("results", name)
    folder.mkdir(exist_ok=True)
    (folder / f"{seed}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], "--live" in sys.argv)
