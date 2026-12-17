"""Intervene on time, reachability and observation only outside the actor."""

import json, math, random, sys
from pathlib import Path
import torch as t
from .free_repeat import act, restore, load, ContactWorld, TIP, RADIUS
from .contact_world.world import APART, DEADLINE
from .free_contact import WIDTH


def initial(m, i):
    w = ContactWorld()
    w.reset(i)
    h = t.zeros(1, 1, WIDTH)
    while not w._h.over:
        angle = w._h.place.get("bud")
        update, events, _ = act(m, w, h)
        taste = next((e for e in events if e["type"] == "bud"), None)
        if taste:
            if angle is not None and not w._h.over and w._h.k == taste["k"]:
                return w, angle, update(), update(taste["tick"])
            return None
        h = update()


def place(w, angle, move, rng):
    q = w.data.qpos[0]
    if move:
        others = [q, *w._h.place.values()]
        while True:
            angle = rng.uniform(-math.pi, math.pi)
            if all(
                abs(math.remainder(angle - b, 2 * math.pi)) >= APART for b in others
            ):
                break
    restore(w, angle)
    return angle, 2 * abs(math.sin((angle - q) / 2)) <= TIP + RADIUS["bud"]


def fork(m, initial_state, i, move, extra, missing):
    src, angle, seen, blind = initial_state
    w = src.fork()
    k = w._h.k
    w._h.age -= extra
    rng = random.Random(i + 965000)
    h = blind if missing else seen
    count = 1
    angle, locked = place(w, angle, move, rng)
    good = False
    stop = "end"
    while not w._h.over and w._h.k == k:
        update, events, locked = act(m, w, h, locked, True)
        tick = None
        for e in events:
            if e["type"] == "fruit":
                good = e["change"] > 0
                stop = "good" if good else "bad"
            elif e["type"] == "timeout":
                stop = "timeout"
            elif e["type"] == "bud":
                count += 1
                if count <= missing:
                    tick = e["tick"]
                if not w._h.over and w._h.k == k:
                    angle, locked = place(w, angle, move, rng)
        h = update(tick)
    return [count - 1, stop, w._h.tick - src._h.tick]


@t.no_grad()
def run(m, start, n=64, depth=2):
    out = []
    for i in range(start, start + n):
        u = initial(m, i)
        if u is None:
            out.append(None)
            continue
        row = {"left": DEADLINE - u[0]._h.age, "store": u[0]._h.store}
        for move in (0, 1):
            for extra in (0, 120):
                for missing in range(depth):
                    row[f"{move}_{extra}_{missing}"] = fork(
                        m, u, i, move, extra, missing
                    )
        out.append(row)
    return out


def report(rows):
    r = [v for v in rows if v]
    print("eligible", len(r))
    for key in list(r[0])[2:]:
        a = [v[key] for v in r]
        k = int(key.split("_")[-1])
        print(
            key,
            sum(x[0] > 0 for x in a),
            sum(x[0] > k for x in a),
            sum(x[0] == k and x[1] == "good" for x in a),
            sum(x[1] == "timeout" for x in a),
        )


if __name__ == "__main__":
    t.set_num_threads(1)
    root = Path("results/recheck")
    root.mkdir(exist_ok=True)
    from .rest_motor import alphabet

    arm = sys.argv[1] if len(sys.argv) > 1 else "diagnostic"
    for seed in (1, 2):
        m = load(seed, "history2")
        if arm in ("persistent", "independent"):
            m.load_state_dict(
                t.load(
                    f"runs/{arm}_contact_{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
        if arm in ("rest", "frozen", "persistent", "independent"):
            m.pulses = alphabet()
        for start in (
            [723900, 724000]
            if arm in ("frozen", "persistent", "independent")
            else [723600] if arm == "diagnostic" else [723700, 723800]
        ):
            rows = run(m, start, depth=2 if arm == "diagnostic" else 3)
            print(seed, start)
            report(rows)
            name = (
                f"diagnostic{seed}" if arm == "diagnostic" else f"{arm}_{seed}_{start}"
            )
            (root / f"{name}.json").write_text(json.dumps(rows))
