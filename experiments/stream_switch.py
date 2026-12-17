"""External targets measure controllability only. No target enters the learner."""

import json, sys
from pathlib import Path
import numpy as np
from .stream_change import Body
from .contact_stream import run
from .contact_learner import Learner


class Switch(Body):
    def reset(self, seed):
        self.i = 0
        return super().reset(seed)

    def step(self, u):
        self.wiring = -1 if 40 <= self.i < 80 else 1
        self.i += 1
        return super().step(u)


def assay(seed, mode, direct):
    m = Learner(seed, bool(direct))
    path = f"own_{seed}_8200000" if mode == "original" else f"plastic_{seed}"
    if direct:
        path = f"linear_{seed}_8600000" if mode == "original" else f"direct_{seed}"
    if direct == "continued":
        m = Learner(seed, True, "metric")
        path = f"metric_{seed}_8600000" if mode == "original" else f"continued_{seed}"
    with np.load(f"runs/stream_{path}.npz") as p:
        if mode != "empty":
            m.w = p["w"]
            if direct == "continued":
                m.quad = p["quad"]
    w = Switch()
    records = []
    for i in range(24):
        m.fast = np.zeros(70)
        rng = np.random.default_rng([seed, 900, i])
        errors = []
        goal = None

        def move(x):
            nonlocal goal
            goal = rng.uniform(-0.25, 0.25)
            u = rng.uniform(-1, 1, 64)
            pred = x[64] + m.predict(x, u)[:, 64]
            return u[np.argmin(abs(pred - goal))]

        def measure(x, u, y):
            if mode in ("online", "empty"):
                m.update(x, u, y, slow=False)
            errors.append(float((goal - y[64]) ** 2))

        run(
            w,
            (9400000 if direct == "continued" else 8700000 if direct else 8500000) + i,
            move,
            measure,
        )
        records.append(errors[:120])
    return records


if __name__ == "__main__":
    seed = int(sys.argv[1])
    direct = len(sys.argv) > 2
    if direct and sys.argv[2] == "continued":
        direct = "continued"
    name = "integrated" if direct == "continued" else "transfer" if direct else "switch"
    data = {
        mode: assay(seed, mode, direct)
        for mode in ("original", "frozen", "online", "empty")
    }
    Path(f"results/stream/{name}_{seed}.json").write_text(json.dumps(data))
