"""E03. Use the same two-sensor training streams as E02."""
import json
import sys
from pathlib import Path
import torch as t
from atcu.metric import MetricRule
from .pairs import stream
from .stream import world
from .e02 import SEEDS


def fit(mode, seed):
    m = MetricRule(mode)
    if not m.power.requires_grad:
        return m
    opt = t.optim.Adam(m.parameters())
    for j in range(2000):
        key = seed*10000+j
        x, y = [z.double() for z in stream(key, 128, (.6, .8)[j % 2])]
        g = t.Generator().manual_seed(key+5000)
        state = m.blank(x[0])
        target = y[:2].clone()
        idx = t.arange(128)
        losses = []
        for k in range(7):
            i = t.randint(2, (128,), generator=g)
            if k == 4:
                target[i, idx] *= -1
            state = m.observe(state, x[i, idx], target[i, idx])
            nxt = t.randint(2, (128,), generator=g)
            pred = (state[0]*x[nxt, idx]).sum(-1)
            losses.append((pred-target[nxt, idx]).square().mean())
        opt.zero_grad()
        t.stack(losses).mean().backward()
        opt.step()
    return m


@t.no_grad()
def evaluate(m, k, rho):
    if k == 2:
        x, y = [z[:2].transpose(0, 1).double() for z in stream(62200, 4096, rho)]
    else:
        x, y = world(63200+k, 4096, k, rho)
    state = m.blank(x[:, 0])
    idx = t.arange(len(x))
    order = t.arange(k).repeat(len(x), 1)
    if k > 2:
        order = t.rand(len(x), k, generator=t.Generator().manual_seed(63300)).argsort(1)
    conflict = y.amin(1) != y.amax(1)
    result = {}
    for phase in ("learn", "refresh", "revise"):
        cols = order if phase != "revise" else order[:, :1]
        for i in cols.T:
            if phase == "revise":
                y[idx, i] *= -1
            state = m.observe(state, x[idx, i], y[idx, i])
        if phase == "refresh":
            continue
        pred = (state[0][:, None]*x).sum(-1)
        for j, col in enumerate(order.T):
            z, target = pred[idx, col], y[idx, col]
            result[f"{phase}_{j}"] = [float((z-target).square().mean()),
                                      float((z*target>0).double().mean()),
                                      float((z[conflict]*target[conflict]>0).double().mean())]
    return result


if __name__ == "__main__":
    t.set_num_threads(1)
    mode = sys.argv[1]
    rows = []
    for seed in SEEDS if MetricRule(mode).power.requires_grad else (None,):
        m = fit(mode, seed)
        print(mode, seed, float(m.power.detach()), flush=True)
        for k in (2, 4, 8):
            for r in (.6, .8, .95):
                metrics = evaluate(m, k, r)
                ok = all(v[0] <= .10 and v[1] >= .95 and v[2] >= .90 for v in metrics.values())
                rows.append(dict(seed=seed, power=m.power.item(), count=k, cosine=r, metrics=metrics, passed=ok))
        print("passed", sum(row["passed"] for row in rows[-9:]), flush=True)
    root = Path("runs/e03")
    root.mkdir(parents=True, exist_ok=True)
    (root/f"{mode}.json").write_text(json.dumps(rows, allow_nan=False)+"\n")
