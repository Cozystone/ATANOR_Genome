"""Assay code holds the probes and logs. Never pass these to Learner."""

import sys, json
from pathlib import Path
import numpy as np
from .contact_stream import run
from .contact_world.world import ContactWorld
from .contact_learner import Learner


def grow(seed, start, arm):
    m = Learner(
        seed,
        arm in ("linear", "quad", "mean", "joint", "metric"),
        arm if arm in ("mean", "joint", "metric") else arm == "quad",
    )
    w = ContactWorld()
    rng = np.random.default_rng(seed)

    def lives(first, n, decide, update):
        rows = []
        for i in range(first, first + n):
            ticks = run(w, i, decide, update)
            rows.append(
                [
                    ticks,
                    sum(e["type"] == "fruit" and e["change"] > 0 for e in w._log),
                    int(w._h.dead),
                ]
            )
        return np.sum(rows, 0).tolist()

    def random(_):
        return rng.uniform(-1, 1)

    def evaluate():
        saved = rng.bit_generator.state
        errors = []

        def score(x, u, y):
            a, b = m.predict(x, [u, -u])[:, :69]
            d = y - x
            errors.append(
                [
                    v
                    for e in [d, d - a, d - b]
                    for v in [e[64] ** 2, np.mean(e[:64] ** 2)]
                ]
            )

        rng.bit_generator.state = np.random.default_rng(seed + 500).bit_generator.state
        random_stats = lives(start + 5000, 12, random, score)
        tracking = []
        for control in [False, True]:
            goals = np.random.default_rng(seed + 600)
            err = []

            def move(x):
                nonlocal goal
                goal = goals.uniform(-0.25, 0.25)
                candidates = goals.uniform(-1, 1, 64)
                pred = m.predict(x, candidates)[:, 64] + x[64]
                return candidates[np.argmin(abs(pred - goal)) if control else 0]

            goal = None

            def check(x, u, y):
                err.append((goal - y[64]) ** 2)

            lives(start + 6000, 12, move, check)
            tracking.append(float(np.mean(err)))
        rng.bit_generator.state = saved
        return dict(
            n=m.n,
            errors=np.mean(errors, 0).tolist(),
            tracking=tracking,
            random=random_stats,
        )

    history = [evaluate()]
    for i in range(4):
        stats = lives(
            start + i * 32,
            32,
            (
                m.decide
                if arm in ("own", "linear", "quad", "mean", "joint", "metric")
                else random
            ),
            m.update,
        )
        history.append(dict(evaluate(), growth=stats))
    checkpoint_rng = json.dumps(m.rng.bit_generator.state)
    history[-1]["own"] = lives(start + 5000, 12, m.decide, lambda *args: None)
    print(seed, arm, history[-1], flush=True)
    path = Path("results/stream")
    path.mkdir(exist_ok=True)
    (path / f"{arm}_{seed}_{start}.json").write_text(json.dumps(history))
    Path("runs").mkdir(exist_ok=True)
    np.savez(
        f"runs/stream_{arm}_{seed}_{start}.npz",
        w=m.w if m.aw is None else m.aw,
        p=m.p,
        n=m.n,
        rng=checkpoint_rng,
        energy=m.energy if m.energy is not None else [],
        quad=m.avg if m.avg is not None else m.quad if m.quad is not None else [],
    )


if __name__ == "__main__":
    grow(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
