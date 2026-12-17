"""Motor reversal is private to the simulator. Counterfactual tests never teach."""

import json, sys
from pathlib import Path
import numpy as np
from .contact_learner import Learner
from .contact_world.world import ContactWorld
from .contact_stream import run


class Body(ContactWorld):
    def step(self, u):
        s, b, done = super().step(self.wiring * u)
        if not done:
            s[-1] = u
        return s, b, done


def experiment(seed, arm):
    world = Body()
    m = Learner(
        seed, arm in ("direct", "continued"), "metric" if arm == "continued" else False
    )
    if arm != "continued":
        p = np.load(
            f"runs/stream_linear_{seed}_8600000.npz"
            if arm == "direct"
            else f"runs/stream_own_{seed}_8200000.npz"
        )
    if arm == "continued":
        p = np.load(f"runs/stream_metric_{seed}_8600000.npz")
        m.quad, m.energy = p["quad"], p["energy"]
        m.rng.bit_generator.state = json.loads(str(p["rng"]))
    m.p, m.w, m.n = p["p"], p["w"], int(p["n"])
    if arm in ("plastic", "direct", "continued"):
        m.fast = np.zeros(70)

    def assay(wiring):
        world.wiring = wiring
        rows = []
        for mode in ("random", "model"):
            saved = None if m.fast is None else m.fast.copy()
            rng = np.random.default_rng(seed + 600)
            errors = []
            goal = None

            def decide(x):
                nonlocal goal
                goal = rng.uniform(-0.25, 0.25)
                u = rng.uniform(-1, 1, 64)
                pred = x[64] + m.predict(x, u)[:, 64]
                return u[np.argmin(abs(pred - goal)) if mode == "model" else 0]

            def measure(x, u, y):
                if m.fast is not None:
                    m.update(x, u, y, slow=False)
                errors.append(float((y[64] - goal) ** 2))

            for i in range(12):
                run(world, 8300000 + i, decide, measure)
            m.fast = saved
            rows.append(float(np.mean(errors)))
        return rows

    before = [assay(d) for d in (1, -1)]
    rng = np.random.default_rng(seed + 700)
    for j, d in enumerate(rng.permutation([1, -1] * 64)):
        world.wiring = d
        run(world, 8400000 + 1000 * seed + j, m.decide, m.update)
    after = [assay(d) for d in (1, -1)]
    np.savez(
        f"runs/stream_{arm}_{seed}.npz",
        p=m.p,
        w=m.w,
        n=m.n,
        rng=json.dumps(m.rng.bit_generator.state),
        energy=m.energy if m.energy is not None else [],
        quad=m.quad if m.quad is not None else [],
        fast=m.fast if m.fast is not None else np.zeros(70),
    )
    print(seed, before, after, flush=True)
    Path(f"results/stream/{arm}_{seed}.json").write_text(
        json.dumps(dict(before=before, after=after))
    )


if __name__ == "__main__":
    experiment(int(sys.argv[1]), sys.argv[2])
