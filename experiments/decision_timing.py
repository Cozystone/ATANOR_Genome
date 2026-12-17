"""Evaluator-only paired forks. No alternative feeds the continuing world."""

import json, sys
from pathlib import Path
import numpy as np
import torch as t
from .modulate_run import run
from .self_motion import Rotor, remaining, command, hit


def trial(seed, gear):
    rows = []
    i = -1
    arm = Rotor(gear, 512)

    def audit(core, start, h, belief, img, order, sign, target, end, u):
        nonlocal i
        i += 1
        if not (64 <= i < 72 or 128 <= i < 136):
            return
        arm.state = start.copy()
        trace = []
        arm.advance(0.13 * u.numpy().ravel() * sign, 3, trace)
        early = t.tensor(trace[0], dtype=t.float32)
        mid = arm.state.copy()

        def finish(v):
            arm.state = mid.copy()
            arm.advance((remaining(u) * v).numpy().ravel() * sign, 11)
            return hit(target, arm.state[:, 1]).astype(bool)

        def read(x):
            return finish(
                command(core.final(t.cat([x, img.repeat(2, 1), u, early / 0.13], 1)))
            )

        actual = read(belief)
        np.testing.assert_allclose(arm.state, end, atol=1e-10, rtol=0)
        moved = u.numpy().ravel() != 0
        candidate = read(h[:, 0]) | read(h[:, 1])
        possible = np.logical_or.reduce([finish(v) for v in (-1, 0, 1)])
        any_pair = possible.copy()
        for first in (-1, 0, 1):
            arm.state = start.copy()
            arm.advance(0.13 * first * sign, 3)
            middle = arm.state.copy()
            for second in (-1, 0, 1):
                arm.state = middle.copy()
                arm.advance(
                    float(remaining(t.tensor(float(first)))) * second * sign, 11
                )
                any_pair |= hit(target, arm.state[:, 1]).astype(bool)
        assert not ((actual | candidate) & ~possible).any()
        miss = ~actual
        metrics = [
            actual,
            moved,
            miss & moved & candidate,
            miss & moved & possible,
            miss & ~moved & possible,
            miss & ~possible & any_pair,
            ~any_pair,
        ]
        assert np.all(np.stack([actual, *metrics[3:]]).sum(0) == 1)
        rows.append(np.stack(metrics, 1).reshape(2, 256, -1).sum(1))

    data = run(seed, gear, "own_pair", audit=audit)
    base = json.loads(Path(f"results/own_pair/{seed}_{gear}.json").read_text())
    assert data["hits"] == base["hits"]
    return np.array(rows).reshape(2, 8, 2, -1)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    root = Path("results/decision_timing")
    root.mkdir(exist_ok=True)
    for gear in (0, 1):
        rows = trial(seed, gear)
        (root / f"{seed}_{gear}.json").write_text(json.dumps(rows.tolist()))
        print(seed, gear, rows.sum(1)[1], flush=True)
