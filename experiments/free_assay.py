"""Original MuJoCo, intervention affects only feedback, never physical store."""

import sys, json, time
from pathlib import Path
import torch as t
from .free_contact import Free, WIDTH, PERIOD, DRAIN
from .consequence import torque
from .contact_world.world import ContactWorld, MODEL, GAP


@t.no_grad()
def life(m, start, regime, mode="own", live=False, arm="base", branch=None):
    w = ContactWorld(regime)
    s, b, done = w.reset(start)
    h = t.zeros(1, 1, WIDTH)
    if branch:
        w, h = branch
        s, b, done = w._out()
        initial = w._h.k
    paired = {}
    masked = False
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
            z = m.vision(t.tensor(s[:64]).view(2, 32))
            y = m.predict(h[0, 0], z)
            scores = y[:, 0 if mode == "near" else 1]
            a = int(scores.argmax())
            if "sym" in arm:
                tied = t.where(scores == scores.max())[0]
                a = int(tied[(tied - 16).abs().argmin()])
            duration = 16 + abs(a - 16) if "var" in arm else PERIOD
            pulses = getattr(m, "pulses", None)
            if pulses:
                duration = len(pulses[a])
            light = 1.0
            changes = []
            offset = len(w._log)
            for j in range(duration):
                s, b, done = w.step(pulses[a][j] if pulses else torque(a, j))
                changes.append(float(b[1]))
                light = min(light, float(s[64]))
                if view and view.is_running():
                    view.sync()
                    time.sleep(0.014)
                if done:
                    break
            if branch and (w._h.k != initial or done):
                return any(e["type"] == "bud" and e["k"] == initial for e in w._log)
            if done:
                break
            if mode == "mask" and not masked:
                for e in w._log[offset:]:
                    if e["type"] == "bud":
                        changes[e["tick"] - w._h.tick + duration - 1] = -DRAIN
                        masked = True
                        break
            d = sum(changes) - duration * changes[0]
            inp = m.trace(z[a], t.tensor(d), t.tensor(light))
            _, h = m.cell(inp.view(1, 1, -1), h)
            if (
                not branch
                and mode == "own"
                and any(
                    e["type"] == "round" and e["dark"] and e["k"] == w._h.k
                    for e in w._log[offset:]
                )
                and any(
                    e["type"] == "fruit" and e["change"] > 0 for e in w._log[offset:]
                )
            ):
                _, short = m.cell(inp.view(1, 1, -1))
                paired[w._h.k] = life(
                    m, start, regime, arm=arm, branch=(w.fork(), short)
                )
    finally:
        if view:
            view.close()
    rows = []
    for e in w._log:
        if e["type"] == "round":
            if e["tick"] + GAP >= w._h.tick:
                break
            rows.append(dict(dark=bool(e["dark"]), bud=False, fruit=0))
        elif e["type"] == "bud":
            rows[-1]["bud"] = True
        elif e["type"] == "fruit":
            rows[-1]["fruit"] = 1 if e["change"] > 0 else -1
    for k, v in paired.items():
        if k < len(rows):
            rows[k]["recent_only"] = v
    return rows


def summarize(lives):
    def stat(rows):
        return [
            len(rows),
            sum(r["bud"] for r in rows),
            sum(r["fruit"] == 1 for r in rows),
            sum(r["fruit"] == 1 and not r["bud"] for r in rows),
        ]

    meals = [r for life in lives for p, r in zip(life, life[1:]) if p["fruit"] == 1]
    buds = [r for life in lives for r in life if r["bud"]]
    return dict(
        first=stat([l[0] for l in lives]),
        dark=stat([r for r in meals if r["dark"]]),
        light=stat([r for r in meals if not r["dark"]]),
        checked=stat(buds),
        first_checked_good=sum(
            next((r["fruit"] == 1 for r in l if r["bud"]), False) for l in lives
        ),
    )


def load(seed, arm="base"):
    path = (
        f"runs/freehistory_{seed}_{arm[-1]}.pt"
        if arm.startswith("history")
        else f"runs/free_{seed}.pt"
    )
    m = Free(arm == "history2")
    m.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return m.eval()


if __name__ == "__main__":
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    arm = sys.argv[2] if len(sys.argv) > 2 else "base"
    m = load(seed, arm)
    motor = "var" if arm.startswith("history") else arm
    if "view" in sys.argv:
        life(m, 723200, "volatile", live=True, arm=motor)
        sys.exit()
    root = (
        Path("results/free_contact") / arm
        if arm != "base"
        else Path("results/free_contact")
    )
    root.mkdir(exist_ok=True, parents=True)
    starts = [723200, 723300] if arm.startswith("history") else [723000, 723100]
    if arm == "history2" or "fresh" in sys.argv:
        starts = [723400, 723500]
    for start in starts:
        results = {}
        for regime, mode in [
            ("volatile", "own"),
            ("stable", "own"),
            ("irrelevant", "own"),
            ("volatile", "near"),
            ("volatile", "mask"),
        ]:
            rows = [
                life(m, i, regime, mode, arm=motor) for i in range(start, start + 32)
            ]
            summary = summarize(rows)
            print(seed, start, regime, mode, *summary.values(), flush=True)
            results[regime + "_" + mode] = dict(summary=summary, lives=rows)
        (root / f"{seed}_{start}.json").write_text(json.dumps(results))
