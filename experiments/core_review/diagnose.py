"""Two structural reads on the contact world, with no learner involved.

    python -m experiments.core_review.diagnose

A. Horizon. From states met in a life, how often can ANY command change the body within H ticks?
   If the answer at H = 1 is about never, a chooser that ranks commands by next-tick body change has nothing to rank,
   however well it predicts.
B. State. At the moment of choosing a fruit, can the feeding kind be told from the current observation alone?
   If not, a model without a state that persists inside a life cannot use what it just felt.
"""

import json
from pathlib import Path
import numpy as np
from ..contact_stream import observe
from ..contact_world.world import ContactWorld, DRAIN, wrap
from ..contact_world.evaluator import Prudent, KP, KD

OUT = Path(__file__).with_name("diagnose.json")
HORIZONS = (1, 2, 4, 8, 16, 32)
GOALS = np.linspace(-np.pi, np.pi, 16, endpoint=False)


def reach(world, goal, ticks):
    """Body change beyond the steady drain when the arm is sent to one angle for some ticks."""
    w = world.fork()
    total = 0.0
    for _ in range(ticks):
        d = w.data
        _, body, done = w.step(float(np.clip(KP * wrap(goal - d.qpos[0]) - KD * d.qvel[0], -1, 1)))
        if done:
            break
        total += float(body[1]) + DRAIN
    return total


def horizon(seeds, driver):
    """Share of sampled states in which some command (H = 1: 16 torques; else 16 reaches) changes the body within H."""
    hits, n, active = dict.fromkeys(HORIZONS, 0), 0, 0
    for seed in seeds:
        world = ContactWorld("stable")
        out = world.reset(seed)
        rng = np.random.default_rng([seed, 5])
        script = Prudent()
        script.begin(seed)
        while not out[2]:
            if world._h.tick % 7 == 3 and world._h.store < 0.95:
                n += 1
                active += world._h.phase == "active"
                one = []
                for u in np.linspace(-1, 1, 16):
                    f = world.fork()
                    _, body, done = f.step(float(u))
                    one.append(0.0 if done else float(body[1]) + DRAIN)
                hits[1] += max(one) - min(one) > 1e-6
                for h in HORIZONS[1:]:
                    gains = [reach(world, g, h) for g in GOALS]
                    hits[h] += max(gains) - min(gains) > 1e-6
            u = float(rng.uniform(-1, 1)) if driver == "random" else script.act(world)
            out = world.step(u)
    return dict(states=n, active=int(active), decidable={h: int(v) for h, v in hits.items()})


def state(seeds):
    """Linear read of the feeding kind from the single observation at the first tick both fruits are in view."""
    xs, ys, last = [], [], []
    for seed in seeds:
        world = ContactWorld("volatile")
        out = world.reset(seed)
        script = Prudent()
        script.begin(seed)
        felt, was = 0.0, "gap"
        while not out[2]:
            h = world._h
            if h.phase == "active" and was == "gap" and h.k > 0:
                xs.append(observe(out[0], out[1]))
                ys.append(int(h.x_good))
                last.append(felt)
            was = h.phase
            n = len(world._log)
            out = world.step(script.act(world))
            for e in world._log[n:]:
                if e["type"] == "fruit":
                    felt = 1.0 if (e["kind"] == "x") == (e["change"] > 0) else -1.0
    x, y, f = np.array(xs, float), np.array(ys), np.array(last)
    cut = len(x) * 2 // 3
    def fit(a):
        a = np.hstack((a, np.ones((len(a), 1))))
        w = np.linalg.lstsq(a[:cut].T @ a[:cut] + 1e-3 * np.eye(a.shape[1]), a[:cut].T @ (2 * y[:cut] - 1), rcond=None)[0]
        return float((((a[cut:] @ w) > 0) == y[cut:]).mean())
    return dict(choices=len(x), held=len(x) - cut, from_observation=fit(x),
                from_observation_and_own_last_meal=fit(np.hstack((x, f[:, None]))),
                base_rate=float(max(y[cut:].mean(), 1 - y[cut:].mean())))


if __name__ == "__main__":
    out = dict(horizon_random=horizon(range(730000, 730024), "random"),
               horizon_scripted=horizon(range(730000, 730024), "scripted"),
               state=state(range(730100, 730228)))
    OUT.write_text(json.dumps(out, indent=1) + chr(10))
    print(json.dumps(out, indent=1))
