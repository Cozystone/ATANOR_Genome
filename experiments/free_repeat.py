"""Evaluation-only repeated opportunity. Original contact code is unchanged."""

import json, math
from pathlib import Path
import torch as t
from .free_assay import load, torque, ContactWorld, MODEL, DRAIN
from .contact_world.world import TIP, RADIUS


def restore(w, angle):
    w._h.place["bud"] = angle
    w.data.mocap_pos[MODEL.body("bud").mocapid[0]] = [
        math.cos(angle),
        math.sin(angle),
        0,
    ]


def act(m, w, h, locked=False, enforce=False, audit=None):
    start_k = w._h.k
    s, _, _ = w._out()
    z = m.vision(t.tensor(s[:64]).view(2, 32))
    scores = m.predict(h[0, 0], z)
    a = int(scores[:, 1].argmax())
    delta = []
    light = 1.0
    offset = len(w._log)
    pulses = getattr(m, "pulses", None)
    for j in range(len(pulses[a]) if pulses else 16 + abs(a - 16)):
        if locked:
            # Prevent a second taste until physical separation. Outside,
            # the world's original dwell code resets the counter to zero.
            w._h.dwell["bud"] = -1
        s, b, end = w.step(pulses[a][j] if pulses else torque(a, j))
        if hasattr(w, "on_frame"):
            w.on_frame(w)
        delta.append(float(b[1]))
        light = min(light, float(s[64]))
        if end:
            break
        if locked:
            angle = w._h.place.get("bud")
            locked = (
                angle is not None
                and 2 * abs(math.sin((angle - w.data.qpos[0]) / 2))
                <= TIP + RADIUS["bud"]
            )
        if w._h.k != start_k and enforce:
            break

    if audit is not None:
        audit.append((z[a], a, scores[a, 0].item(), delta, light))

    def update(mask_tick=None, gain=0.0):
        ds = delta.copy()
        if mask_tick is not None:
            ds[mask_tick - w._h.tick + len(ds) - 1] = gain - DRAIN
        tr = m.trace(z[a], t.tensor(sum(ds) - len(ds) * ds[0]), t.tensor(light))
        return m.cell(tr.view(1, 1, -1), h)[1]

    return update, w._log[offset:], locked


@t.no_grad()
def pair(m, i):
    w = ContactWorld()
    w.reset(i)
    h = t.zeros(1, 1, 24)
    while not w._h.over:
        angle = w._h.place.get("bud")
        update, events, _ = act(m, w, h)
        taste = next((e for e in events if e["type"] == "bud"), None)
        if taste is None:
            h = update()
            continue
        k = taste["k"]
        if angle is None or w._h.over or w._h.k != k:
            return None
        restore(w, angle)
        results = []
        for mask in [False, True]:
            f = w.fork()
            state = update(taste["tick"] if mask else None)
            locked = (
                2 * abs(math.sin((angle - f.data.qpos[0]) / 2)) <= TIP + RADIUS["bud"]
            )
            offset = len(f._log)
            while not f._h.over and f._h.k == k:
                revise, _, locked = act(m, f, state, locked, True)
                state = revise()
            events = f._log[offset:]
            repeat = any(e["type"] == "bud" for e in events)
            good = any(e["type"] == "fruit" and e["change"] > 0 for e in events)
            results.append([repeat, good and not repeat])
        return results
    return None


if __name__ == "__main__":
    t.set_num_threads(1)
    out = {}
    for seed in [1, 2]:
        m = load(seed, "history2")
        rows = [pair(m, i) for i in range(723600, 723664)]
        out[seed] = rows
        eligible = t.tensor([r for r in rows if r is not None])
        print(seed, len(eligible), eligible.sum(0))
    Path("results/free_contact/repeat.txt").write_text(json.dumps(out))
