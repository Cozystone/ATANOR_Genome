"""Evaluator-only same-history projection and feedback interventions."""

from pathlib import Path
import json
import numpy as np
import torch as t
from .modulate_run import run
from .self_motion import command, remaining, Rotor, hit


def fork_states(h, belief, order):
    idx = t.arange(len(h))
    f = t.as_tensor(order).repeat_interleave(len(h) // 2)
    return t.cat([belief, h[idx, f], h[idx, 1 - f]])


class Audit:
    def __init__(self, b):
        self.arm = Rotor(b, 1)
        self.rows = []

    def __call__(self, core, start, h, belief, image, order, sign, target, end, chosen):
        n = len(image)
        selected = fork_states(h, belief, order)
        u = command(core.first(selected))
        t.testing.assert_close(u[: 2 * n], chosen)
        self.arm.state = np.tile(start, (3, 1))
        trace = []
        self.arm.advance(0.13 * u.numpy().ravel() * np.tile(sign, 3), 3, trace)
        obs = t.tensor(trace[0], dtype=t.float32) / 0.13
        x = t.cat([selected, image.repeat(6, 1), u, obs], 1)
        masked = x.clone()
        masked[:, -3:] = 0
        c = remaining(u.repeat(2, 1)) * command(core.final(t.cat([x, masked])))
        self.arm.state = np.tile(self.arm.state, (2, 1))
        self.arm.advance(c.numpy().ravel() * np.tile(sign, 6), 11)
        np.testing.assert_allclose(self.arm.state[: 2 * n], end, rtol=0, atol=1e-10)
        hits = hit(np.tile(target, 6), self.arm.state[:, 1]).reshape(6, 2, n)
        changed = (u.reshape(3, 2, n) != chosen.reshape(2, n)).numpy()
        self.rows.append(np.concatenate([hits, changed[1:]]).sum(2).tolist())


def report(folder):
    data = np.stack(
        [json.loads(p.read_text()) for p in sorted(folder.glob("*_*.json"))]
    )
    for start, size in [(104, 24), (128, 8), (168, 24)]:
        scores = (
            data[:, start : start + size].mean(1).transpose(0, 2, 1).reshape(8, 8) / 256
        )
        print(
            start,
            scores.mean(0).round(4),
            "gains",
            (scores[:, 1] - scores[:, 0]).round(4),
            flush=True,
        )


if __name__ == "__main__":
    folder = Path("results/selection")
    folder.mkdir(exist_ok=True)
    for seed in (1, 2):
        for b in (0, 1):
            audit = Audit(b)
            result = run(seed, b, "competitive", audit)
            path = f"{seed}_{b}.json"
            baseline = json.loads((Path("results/competitive") / path).read_text())
            assert all(result[k] == v for k, v in baseline.items())
            (folder / path).write_text(json.dumps(audit.rows))
            print(seed, b, "matched", flush=True)
    report(folder)
