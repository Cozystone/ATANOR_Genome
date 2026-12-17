"""Original ContactWorld only. No hidden variables enter the network."""

import json, sys, time
from pathlib import Path
import torch as t
from .consequence import Consequence, torque
from .contact_world.world import ContactWorld, REGIMES, MODEL
from .contact_world.evaluator import tally, pool


@t.no_grad()
def life(
    m,
    seed,
    regime,
    clear=False,
    live=False,
    audit=None,
    variable=False,
    mask=False,
    sensory=None,
    symmetry=False,
    boot_delay=0,
):
    w = ContactWorld(regime)
    sense, body, done = w.reset(seed)
    for _ in range(boot_delay):
        sense, body, done = w.step(0.0)
        if done:
            break
    if mask:
        w = w.fork(mask=True)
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
            scores = m.predict(h[0].expand(33, -1), z, s)[:, 0]
            i = scores.argmax().item()
            if symmetry:
                maxima = a[scores == scores.max()]
                i = maxima[(maxima - maxima.float().mean()).abs().argmin()].item()
            if audit:
                audit.before(w)
            offset = len(w._log) if sensory else 0
            changes = []
            light = 1.0
            for j in range(16 + abs(i - 16) if variable else 32):
                sense, body, done = w.step(torque(i, j))
                changes.append(float(body[1]))
                if done:
                    break
                light = min(light, float(sense[64]))
                if view and view.is_running():
                    view.sync()
                    time.sleep(0.012)
            if sensory:
                sensory(w, offset, changes, h, i)
            if not done and not clear:
                obs = m.trace(
                    z[i],
                    a[i],
                    s[i],
                    m.innovation(changes)
                    if hasattr(m, "innovation")
                    else t.tensor(body[0]) - s[i],
                    t.tensor(light),
                )
                if hasattr(m, "observe"):
                    obs = m.observe(
                        h[0, 0], z[i], s[i], m.innovation(changes), t.tensor(light)
                    )
                if audit:
                    audit.after(w, m, sense, body, h, z[i], a[i], s[i], light)
                _, h = m.cell(obs.reshape(1, 1, -1), h)
    finally:
        if view:
            view.close()
    row = tally(w)
    meals = {e["k"]: e["change"] for e in w._log if e["type"] == "fruit"}
    row["repaired"] = sum(v < 0 and meals.get(k + 1, 0) > 0 for k, v in meals.items())
    flips = [e["k"] for e in w._log if e["type"] == "round" and e["flipped"]]
    opportunities = [k for k in flips if meals.get(k, 0) < 0 and k + 1 not in flips]
    row["opportunity_life"] = int(bool(opportunities))
    row["survived_flip"] = int(bool(flips) and not row["died"])
    row["repair_life"] = int(any(meals.get(k + 1, 0) > 0 for k in opportunities))
    row["joint"] = row["repair_life"] * (1 - row["died"])
    row["flips"] = len(flips)
    row["flip_next"] = sum(meals.get(k + 1, 0) > 0 for k in flips)
    if audit:
        audit.finish(w)
    return row


def run(seed, name, live, fresh=False, replica=False):
    m = Consequence(seed)
    base = "contact_cross" if name in ("muted_cross", "duration") else name
    if base in ("contact_cross", "feedback_capture", "neutral_capture"):
        m.interactions()
    m.load_state_dict(t.load(f"runs/{base}_{seed}.pt", weights_only=True))
    if name == "muted_cross":
        del m.cross
    result = {}
    for clear in (False, True):
        rows = {}
        for regime in REGIMES:
            r = pool(
                [
                    life(
                        m,
                        (720300 if replica else 720100 if fresh else 720000) + i,
                        regime,
                        clear,
                        live and not clear and regime == "volatile" and i == 0,
                        variable=name == "duration",
                    )
                    for i in range(64 if fresh or replica else 32)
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
    folder = Path(
        "results", name + ("_replica" if replica else "_fresh" if fresh else "")
    )
    folder.mkdir(exist_ok=True)
    (folder / f"{seed}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        sys.argv[2],
        "--live" in sys.argv,
        "--fresh" in sys.argv,
        "--replica" in sys.argv,
    )
