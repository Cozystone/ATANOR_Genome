"""Evaluator-only gear intervention."""

from pathlib import Path
import json, sys
from functools import lru_cache
import torch as t
import numpy as np
from .self_motion import grid, frames


@lru_cache
def overlap():
    c = grid()[:, 2] * 0.26
    return float((c - 0.19).max()), float((c + 0.19).clamp_max(1).min())


@lru_cache
def endpoints(gear):
    from .self_motion import remaining, Rotor

    u = np.repeat(np.arange(-1.0, 2.0), 3)
    v = np.tile(np.arange(-1.0, 2.0), 3)
    arm = Rotor(gear, len(u))
    arm.advance(0.13 * u, 3)
    arm.advance(remaining(u) * v, 11)
    return arm.state[:, 1].reshape(3, 3)


def coverage(bounds, gear, slack=0.0):
    lo, hi = bounds
    radius = 2 * np.arcsin(0.105) + slack
    positions = endpoints(gear)
    # These commands have disjoint angular contact intervals within each row.
    assert (np.diff(positions, axis=1) > 2 * radius).all()
    return np.stack(
        [
            np.maximum(
                0,
                np.minimum(hi, s * positions + radius)
                - np.maximum(lo, s * positions - radius),
            ).sum(1)
            / (hi - lo)
            for s in (-1, 1)
        ],
        1,
    )


@lru_cache
def hard_range(gear):
    r = 2 * np.arcsin(0.105)
    c = float(grid()[gear, 2]) * 0.26
    positions = endpoints(gear)
    return max(c - 0.19, positions[0, 2] + r, positions[2, 2] - r), min(
        1.0, c + 0.19, positions[1, 2] + r, positions[2, 2] + r
    )


def shared_scene(eye, q, gear=None):
    n = len(q)
    lo, hi = overlap() if gear is None else hard_range(gear)
    assert hi > lo
    side = (t.rand(n, 1, device=q.device) > 0.5).float() * 2 - 1
    g = side * (lo + (hi - lo) * t.rand(n, 1, device=q.device))
    f = t.nn.functional.normalize(t.randn(n, 16, device=q.device))
    image = eye(t.nn.functional.avg_pool2d(frames(f, g.flatten(), True), 8))
    return image, g, None, None


def report(folder):
    for seed in (1, 2):
        for gear in (0, 1):
            x = json.loads((folder / f"{seed}_{gear}.json").read_text())
            h = np.array(x["hits"])[:, :2] / 256
            metrics = [
                h[a:b].mean(0)
                for a, b in [(40, 64), (104, 128), (128, 136), (168, 192)]
            ]
            print(
                seed,
                gear,
                np.stack(metrics + [np.array(x["probes"])[1, :2]], -1).round(4),
            )


if __name__ == "__main__":
    from .modulate_run import run

    hard = "--hard" in sys.argv
    folder = Path("results/hard_range" if hard else "results/gear_audit")
    folder.mkdir(exist_ok=True)
    if "--report" in sys.argv:
        report(folder)
    else:
        b = int(sys.argv[1])
        for seed in (1, 2):
            result = run(seed, b, "both_moves", matched="hard" if hard else True)
            (folder / f"{seed}_{b}.json").write_text(json.dumps(result))
            print(seed, b, flush=True)
