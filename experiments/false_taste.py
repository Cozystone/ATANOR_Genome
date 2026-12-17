"""Causal conflict assay. Only scorer reads the event log."""

import sys, json
from pathlib import Path
import torch as t
from .free_repeat import act
from .free_assay import load, ContactWorld
from .rest_motor import alphabet
from .free_contact import WIDTH, DRAIN
from .contact_world.world import MEAL, DARK, _rng

ROOT = Path("results/conflict")


def model(seed, arm):
    if arm == "relative":
        m = model(seed, "cross")
        m.relative = True
        return m
    if arm == "local":
        m = model(seed, "robust")
        m.cell.local = True
        return m
    if arm in ("robust", "cross"):
        from .robust_contact import Robust

        return Robust(
            model(seed, "sensory" if arm == "cross" else "tied"), model(seed, "channel")
        )
    if arm == "tied":
        m = model(seed, "clock")
        from .symmetric import tie

        tie(m)
        return m
    if arm in ("mirror", "invariant"):
        from .symmetric import Symmetric

        return Symmetric(model(seed, "clock"), arm == "invariant")
    m = load(seed, "history2")
    if arm in (
        "sensory",
        "channel",
        "gain",
        "preserved",
        "state",
        "clock",
        "cost",
        "realized",
        "covered",
    ):
        from .forecast_gain import Modulated

        m.cell = Modulated(m.cell)
    if arm in ("cost", "realized", "covered"):
        from .long_forecast import LongForecast

        m.head = LongForecast(m.head)
    m.pulses = alphabet()
    m.load_state_dict(
        t.load(f"runs/{arm}_contact_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return m


def read(m, w, h, invert=False, record=None):
    k = w._h.k
    check = False
    while not w._h.over and w._h.k == k:
        update, events, _ = act(m, w, h)
        h = update()
        for e in events:
            if e["type"] == "bud":
                check = True
                if record is not None and not w._h.over:
                    opposite = update(e["tick"], -e["change"])
                    z = m.vision(t.tensor(w._out()[0][:64]).view(2, 32))
                    factual = m.predict(h[0, 0], z)
                    alt = m.predict(opposite[0, 0], z)
                    a = int(factual[:, 1].argmax())
                    record["near_after"] = factual[a, 0].item()
                    record["near_inverted"] = alt[a, 0].item()
                    record["move_changed"] = a != int(alt[:, 1].argmax())
                if invert:
                    h = update(e["tick"], -e["change"])
            if e["type"] == "fruit":
                return [check, 1 if e["change"] > 0 else -1]
    return [check, 0]


def shadow(m, h, z, delta, light):
    d = sum(delta) - len(delta) * delta[0]
    tr = m.trace(z, t.tensor(d), t.tensor(light))
    return m.cell(tr.view(1, 1, -1), h)[1]


@t.no_grad()
def episode(m, i, intervene=False, frame=None, probe=None):
    w = ContactWorld()
    w.reset(i)
    if frame:
        w.on_frame = frame
    h = t.zeros(1, 1, WIDTH)
    row = {"start": i}
    while not w._h.over:
        update, events, _ = act(m, w, h)
        h = update()
        taste = next((e for e in events if e["type"] == "bud"), None)
        if taste:
            break
    if w._h.over or w._h.k != taste["k"]:
        return row
    k = w._h.k
    future = i
    while _rng(future, 1, k + 1).random() < DARK:
        future += 1
    w = w.fork(future=future)
    if frame:
        w.on_frame = frame
    correct = h
    h = update(taste["tick"], -taste["change"])
    row["truth"] = read(m, w.fork(), correct)
    while not w._h.over and w._h.k == k:
        info = []
        update, events, _ = act(m, w, h, audit=info)
        z, a, near, delta, light = info[0]
        expected = m.predict(correct[0, 0], z[None])[0, 0].item()
        correct = shadow(m, correct, z, delta, light)
        h = update()
        fruit = next((e for e in events if e["type"] == "fruit"), None)
        if fruit:
            row.update(
                near=near,
                expected=expected,
                wrong=fruit["change"] < 0,
                store=w._h.store,
            )
            if not (row["wrong"] and row["truth"] == [False, 1] and near > 0):
                return row
            assert not w._h.dark
            if probe:
                row["cost_pair"] = probe(m, w, h)
            success = update(fruit["tick"], MEAL)
            if intervene:
                hook = m.cell.gain.register_forward_hook(
                    lambda mod, args, out: t.zeros_like(out)
                )
                try:
                    baseline = update()
                finally:
                    hook.remove()
                row["scale"] = float(h.norm() / baseline.norm().clamp_min(1e-12))
                row["identity"] = read(m, w.fork(), baseline)
            live = w.fork()
            if frame:
                live.on_frame = frame
            row["conflict"] = read(m, live, h, record=row if intervene else None)
            row["expected_harm"] = read(m, w.fork(), correct)
            row["agreement"] = read(m, w.fork(), success)
            row["other_law"] = read(m, w.fork(flip=True), h)
            row["reversed"] = read(m, w.fork(), h, True)
            return row
    return row


def summary(rows):
    r = [v for v in rows if "conflict" in v]

    def arm(name):
        a = [v[name] for v in r]
        return [
            sum(u for u, y in a),
            sum(u and y == 1 for u, y in a),
            sum(not u and y == 1 for u, y in a),
            sum(y == 0 for u, y in a),
        ]

    return [
        sum("truth" in v for v in rows),
        sum(v.get("wrong", False) for v in rows),
        len(r),
        sum(v["expected"] < 0 for v in r),
        *[arm(k) for k in ("conflict", "expected_harm", "agreement", "reversed")],
    ]


if __name__ == "__main__":
    t.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    for arm in sys.argv[1:2]:
        for seed in (1, 2):
            m = model(seed, arm)
            for start in [int(j) for j in sys.argv[2:]] or [724300, 724500, 724600]:
                rows = [episode(m, i) for i in range(start, start + 64)]
                print(arm, seed, start, summary(rows), flush=True)
                (ROOT / f"{arm}_{seed}_{start}.json").write_text(json.dumps(rows))
