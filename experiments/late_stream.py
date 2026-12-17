"""Evaluate frozen late heads using only their own past motor stream."""

import json
from pathlib import Path
import sys
import numpy as np
import torch as t
from .self_motion import (
    Pool,
    Strip,
    grid,
    scene,
    remaining,
    command,
    blind,
    Rotor,
    hit,
    LIVE,
)


from .late_trace import sense_motion


@t.no_grad()
def run(seed, b, live, brake=False):
    n = 256
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    eye.cuda()
    first, second = Pool(21), Pool(23)
    for m, w in zip(
        (first, second),
        t.load(f"runs/late_motion_{seed}.pt", map_location="cpu", weights_only=True),
    ):
        m.load_state_dict(w)
    traced = "--trace" in sys.argv
    if traced:
        second = Pool(25)
        second.load_state_dict(
            t.load(f"runs/late_trace_{seed}.pt", map_location="cpu", weights_only=True)
        )
    ongoing = "--ongoing" in sys.argv
    if ongoing:
        from .ongoing import load

        assert not brake
        first, second = load(seed)
        traced = True
    bank = (474000 if ongoing else 471000) + 2 * seed + b
    t.manual_seed(bank)
    rng = np.random.default_rng(bank)
    arm = Rotor(b, n * 4)
    history = t.zeros(4 * n, 4)
    increment = t.zeros(4 * n, 1)
    law = rng.choice([-1.0, 1.0], n)
    q = grid()[b].expand(n, -1).cuda()
    from .late_trace import basis

    impulse = basis()[b, :, -1].double().numpy()
    audit = []
    possible = []
    rows = []
    for i in range(192):
        if i:
            law = law * np.where(rng.random(n) < 0.125, -1.0, 1.0)
        sign = np.tile(law, 4)
        h, g, _, _ = scene(eye, q, True)
        x = t.cat([h.cpu().repeat(4, 1), history], 1)
        u = command(first(blind(x), increment) if ongoing else first(blind(x)))
        u[n : 2 * n] = u[:n][rng.permutation(n)]
        u[2 * n : 3 * n] = 0
        assert t.equal(u[:n].sort(0).values, u[n : 2 * n].sort(0).values)
        if brake:
            arm.state[:, 2] = 0
        start = arm.state.copy()
        target = start[:, 1] + np.tile(g.cpu().numpy().ravel(), 4)
        a = 0.13 * u.numpy().ravel() * sign
        z = sense_motion(arm, a, traced)
        z[3 * n :] = 0
        y = t.cat([x, u, z], 1)
        if ongoing:
            previous_increment = increment
            factual = arm.state[:n].copy()
        v = command(second(y, increment) if ongoing else second(y))
        c = remaining(u) * v
        applied = c.numpy().ravel() * sign
        obs = t.tensor(arm.advance(applied, 3), dtype=t.float32)[:, None]
        history = t.cat([history[:, 2:], c / 0.26, obs / 0.26], 1)
        trace = [] if ongoing else None
        arm.advance(applied, 8, trace)
        if ongoing and "--zero-last" not in sys.argv:
            increment = t.tensor(trace[0][:, -1:] / 0.13, dtype=t.float32)
        ok = hit(target, arm.state[:, 1]).reshape(4, n)
        actions = np.arange(-1.0, 2.0)
        drift = start[:n, 2, None, None] * impulse[0]
        delta = (
            drift
            + 0.13 * actions[:, None] * impulse[1]
            + remaining(actions[:, None]) * actions * impulse[2]
        )
        reachable = hit((target[:n] - start[:n, 1])[:, None, None], delta)
        actual = (u[:n].numpy().ravel() * sign[:n]).astype(int) + 1
        conditional = reachable[np.arange(n), actual].any(1)
        assert (conditional | ~ok[0]).all()
        possible.append([int(reachable.any((1, 2)).sum()), int(conditional.sum())])
        move = u.abs().numpy().reshape(4, n)
        if live:
            LIVE.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        target[0],
                        [a[0], applied[0], applied[0]],
                        0,
                        start[0].tolist(),
                    ]
                )
            )
        change = law != last if i else np.zeros(n, bool)
        masks = [
            np.ones(n, bool),
            change,
            ~change & prior if i >= 2 else np.zeros(n, bool),
            ~change & ~prior if i >= 2 else np.zeros(n, bool),
        ]
        rows.append(
            [
                [
                    int(mask.sum()),
                    *ok[:, mask].sum(1).tolist(),
                    *move[:, mask].sum(1).astype(int).tolist(),
                ]
                for mask in masks
            ]
        )
        if ongoing and "--paired-audit" in sys.argv:
            twin = Rotor(b, n)
            twin.state = start[:n].copy()
            alt = sense_motion(twin, -a[:n], True)
            measured = ok[0]
            data = [measured]
            for evidence in [z[:n], t.zeros_like(alt), alt]:
                fork = t.cat([x[:n], u[:n], evidence], 1)
                out = command(second(fork, previous_increment[:n]))
                branch = (remaining(u[:n]) * out).numpy().ravel() * sign[:n]
                twin.state = factual.copy()
                twin.advance(branch, 11)
                data += [
                    hit(target[:n], twin.state[:, 1]),
                    out.numpy().ravel() != v[:n, 0].numpy(),
                ]
            assert np.array_equal(measured, data[1])
            carry = start[:n, 2] * impulse[0]
            data += [abs(carry + a[:n] * impulse[1]) < abs(carry)]
            audit.append(
                [
                    [int(mask.sum()), *[int(d[mask].sum()) for d in data]]
                    for mask in masks
                ]
            )
        last, prior = law, change
    assert np.allclose(arm.state[:, 0], 134.4)
    counts = np.array(rows).sum(0)
    r = counts[:, 1:] / counts[:, :1]
    passed = bool(
        r[0, 0] >= max(r[0, 1:3]) + 0.03
        and r[2, 0] >= r[2, 3] + 0.10
        and r[2, 4] >= r[3, 4] + 0.20
    )
    print(seed, b, passed, r[:, [0, 1, 2, 3, 4]].round(3), flush=True)
    if ongoing:
        passed = passed and bool(r[0, 0] >= 0.80)
    return dict(
        **(dict(audit=audit) if audit else {}),
        bank=bank,
        passed=passed,
        rows=rows,
        possible=possible,
    )


if __name__ == "__main__":
    brake = "--brake" in sys.argv
    path = Path(
        ("results/ongoing_zero" if "--zero-last" in sys.argv else "results/ongoing")
        if "--ongoing" in sys.argv
        else "results/trace_stream"
        if "--trace" in sys.argv
        else "results/late_brake"
        if brake
        else "results/late_stream"
    )
    if "--paired-audit" in sys.argv:
        assert "--ongoing" in sys.argv and "--zero-last" not in sys.argv
        path = Path("results/ongoing_audit")
    path.mkdir(exist_ok=True)
    for seed in (1, 2):
        for b in (0, 1):
            (path / f"{seed}_{b}.json").write_text(
                json.dumps(run(seed, b, "--live" in sys.argv, brake))
            )
