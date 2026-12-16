"""E02. No gradients or optimizer state at test time."""
import json
from pathlib import Path
import torch as t
from atcu.plastic import PlasticReadout
from .pairs import stream

SEEDS = (62101, 62102, 62103)


def train(mode, seed):
    t.manual_seed(seed)
    m = PlasticReadout(mode)
    if mode in ("delta", "frozen"):
        return m
    opt = t.optim.Adam(m.parameters())
    for j in range(2000):
        key = seed * 10000 + j
        x, y = stream(key, 128, (.6, .8)[j % 2])
        g = t.Generator().manual_seed(key + 5000)
        w = t.zeros_like(x[0])
        target = y[:2].clone()
        idx = t.arange(len(w))
        losses = []
        for k in range(8):
            i = t.randint(2, (len(w),), generator=g)
            if k == 4:
                target[i, idx] *= -1
            w = m.observe(w, x[i, idx], target[i, idx])
            # Only a subsequent sensory outcome supervises the rule.
            if k < 7:
                nxt = t.randint(2, (len(w),), generator=g)
                losses.append((m(w, x[nxt, idx]) - target[nxt, idx]).square().mean())
        opt.zero_grad()
        t.stack(losses).mean().backward()
        opt.step()
    return m


@t.no_grad()
def evaluate(m, rho):
    x, y = stream(62200, 4096, rho)
    conflict = y[0] != y[1]
    w = t.zeros_like(x[0])
    out = {}
    for k in range(5):
        w = m.observe(w, x[k], y[k])
        if k not in (1, 4):
            continue
        for i, name in enumerate(("A", "B")):
            key = ("learn_" if k == 1 else "revise_") + name
            expected = y[4] if k == 4 and i == 0 else y[i]
            pred = m(w, x[i])
            out[key] = dict(mse=float((expected-pred).square().mean()),
                            correct=float((pred*expected > 0).float().mean()),
                            conflict=float((pred[conflict]*expected[conflict] > 0).float().mean()))
    return out


if __name__ == "__main__":
    import sys
    t.set_num_threads(1)
    mode = sys.argv[1]
    rows = []
    for seed in SEEDS if mode in ("joint", "rate") else (None,):
        m = train(mode, seed or 0)
        report = {str(r): evaluate(m, r) for r in (.6, .8, .95)}
        rows.append(dict(seed=seed, report=report))
        print(mode, seed, [[round(p["mse"], 3) for p in v.values()] for v in report.values()], flush=True)
    path = Path("runs") / "e02"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{mode}.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
