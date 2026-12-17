"""Matched physical tests. Regime labels are used only in the world and accounting."""

import json
from pathlib import Path
import sys, time
import torch as t
import numpy as np
from .volatility import Controller, vision, signals
from .self_motion import scene, grid, remaining, command, hit, Rotor, LIVE


@t.no_grad()
def evaluate(seed, b, mode, live):
    bank = (477000 if mode == "fresh" else 476000) + 2 * seed + b
    model = Controller()
    model.load_state_dict(
        t.load(f"runs/volatility_{seed}.pt", map_location="cpu", weights_only=True)
    )
    eye = vision(seed)
    rng = np.random.default_rng(bank)
    t.manual_seed(bank)
    n = 256
    carry = "--carry" in sys.argv
    if carry:
        from .volatility import Correction

        adjust = Correction()
        adjust.load_state_dict(
            t.load(
                f"runs/volatility_carry_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    last = t.zeros(3 * n, 1)
    q = grid()[b].expand(n, -1).cuda()
    arm = Rotor(b, 3 * n)
    fork = Rotor(b, n)
    hidden = t.zeros(1, 3 * n, 16)
    rows = []
    volatile = rng.random(n) < 0.5
    law = rng.choice([-1.0, 1.0], n)
    for i in range(192):
        if i:
            if mode != "continuous":
                rest = []
                arm.advance(np.zeros(3 * n), 14, rest)
                last = t.tensor(rest[0][:, -1:] / 0.13, dtype=t.float32)
            volatile ^= rng.random(n) < (1 / 48 if mode == "fresh" else 1 / 32)
            hazard = (
                np.where(volatile, 0.48, 0.02) if mode == "fresh" else 0.5 * volatile
            )
            law = law * np.where(rng.random(n) < hazard, -1.0, 1.0)
        sign = np.tile(law, 3)
        start = arm.state.copy()
        u = command(
            model.first(hidden[0]) + (adjust(hidden[0], last, True) if carry else 0)
        )
        u[n : 2 * n] = u[:n][rng.permutation(n)]
        u[2 * n :] = 0
        assert t.equal(u[:n].sort(0).values, u[n : 2 * n].sort(0).values)
        a = 0.13 * u.numpy().ravel() * sign
        trace = []
        arm.advance(a, 3, trace)
        early = t.tensor(trace[0], dtype=t.float32)
        h, g, _, _ = scene(eye, q, True)
        goal = start[:, 1] + np.tile(g.cpu().numpy().ravel(), 3)
        x = t.cat([hidden[0], h.cpu().repeat(3, 1), u, early / 0.13], 1)
        v = command(model.final(x) + (adjust(x, last, False) if carry else 0))
        masked = x[:n].clone()
        masked[:, -3:] = 0
        alt = command(
            model.final(masked) + (adjust(masked, last[:n], False) if carry else 0)
        )
        fork.state = arm.state[:n].copy()
        fork.advance((remaining(u[:n]) * alt).numpy().ravel() * law, 11)
        masked_hit = hit(goal[:n], fork.state[:, 1])
        c = remaining(u) * v
        applied = c.numpy().ravel() * sign
        response = t.tensor(arm.advance(applied, 3), dtype=t.float32)[:, None]
        final = []
        arm.advance(applied, 8, final)
        last = t.tensor(final[0][:, -1:] / 0.13, dtype=t.float32)
        _, hidden = model.cell(signals(u, early, c, response)[:, None], hidden)
        success = hit(goal, arm.state[:, 1]).reshape(3, n)
        fields = [
            *success,
            masked_hit,
            u[:n, 0].numpy() != 0,
            (v[:n] != alt).numpy().ravel(),
        ]
        rows.append(
            [
                [int(mask.sum()), *[int(f[mask].sum()) for f in fields]]
                for mask in (~volatile, volatile)
            ]
        )
        if live:
            LIVE.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        goal[0],
                        [a[0], applied[0], applied[0]],
                        0,
                        start[0].tolist(),
                    ]
                )
            )
    assert np.allclose(
        arm.state[:, 0], 134.4 + (0 if mode == "continuous" else 191 * 0.7)
    )
    counts = np.array(rows).sum(0)
    assert counts[:, 0].sum() == 192 * n
    s, w = counts[:, 1:] / counts[:, :1]
    total = counts.sum(0)
    diff = (total[1] - total[2]) / total[0]
    passed = bool(
        w[4] - s[4] >= 0.20
        and diff >= 0.03
        and w[0] >= max(w[2], w[3]) + 0.10
        and s[0] >= 0.90
    )
    print(mode, seed, b, passed, round(diff, 4), s.round(3), w.round(3), flush=True)
    return dict(bank=bank, passed=passed, rows=rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("screen", "fresh", "continuous")
    path = (
        Path(
            "results/volatility_carry"
            if "--carry" in sys.argv
            else "results/volatility"
        )
        / mode
    )
    path.mkdir(exist_ok=True, parents=True)
    for seed in (1, 2):
        for b in (0, 1):
            (path / f"{seed}_{b}.json").write_text(
                json.dumps(evaluate(seed, b, mode, "--live" in sys.argv))
            )
