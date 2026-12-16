"""The same stream and gate as E03 with a learned representation."""
import sys
import json
from pathlib import Path
import torch as t
from .e02 import SEEDS
from .pairs import stream
from .stream import world
from atcu.expansion import Expansion


def train(kind, seed):
    t.manual_seed(seed)
    m = Expansion(kind)
    if kind == "frozen":
        return m
    opt = t.optim.Adam(m.parameters())
    idx = t.arange(128)
    for j in range(2000):
        key = seed*10000+j
        x, y = stream(key, 128, (.6, .8)[j % 2])
        features = m(x[:2])
        g = t.Generator().manual_seed(key+5000)
        target = y[:2].clone()
        w = t.zeros_like(features[0])
        losses = []
        for k in range(7):
            i = t.randint(2, (128,), generator=g)
            if k == 4:
                target[i, idx] *= -1
            z = features[i, idx]
            w = w+(target[i, idx]-(z*w).sum(-1))[:, None]*z
            nxt = t.randint(2, (128,), generator=g)
            losses.append(((features[nxt, idx]*w).sum(-1)-target[nxt, idx]).square().mean())
        opt.zero_grad()
        t.stack(losses).mean().backward()
        opt.step()
    return m


@t.no_grad()
def evaluate(m, k, rho):
    if k == 2:
        x, y = [z[:2].transpose(0, 1) for z in stream(62200, 4096, rho)]
    else:
        x, y = [z.float() for z in world(63200+k, 4096, k, rho)]
    idx = t.arange(len(x))
    order = t.arange(k).repeat(len(x), 1)
    if k > 2:
        order = t.rand(len(x), k, generator=t.Generator().manual_seed(63300)).argsort(1)
    features = m(x)
    overlap = (features[:, 0]*features[:, 1]).sum(-1)
    info = dict(abs_cos=float(overlap.abs().mean()), rms_cos=float(overlap.square().mean().sqrt()),
                zero_fraction=float((features == 0).float().mean()),
                silent=float((features.norm(dim=-1)==0).float().mean()))
    mixed = y.amin(1)!=y.amax(1)
    w = t.zeros_like(features[:, 0])
    metrics = {}
    for phase in ("learn", "refresh", "revise"):
        cols = order if phase != "revise" else order[:, :1]
        for i in cols.T:
            if phase == "revise":
                y[idx, i] *= -1
            z = features[idx, i]
            w = w+(y[idx, i]-(z*w).sum(-1))[:, None]*z
        if phase == "refresh":
            continue
        pred = (w[:, None]*features).sum(-1)
        for j, col in enumerate(order.T):
            p, v = pred[idx, col], y[idx, col]
            metrics[f"{phase}_{j}"] = [float((p-v).square().mean()),
                                        float((p*v>0).float().mean()),
                                        float((p[mixed]*v[mixed]>0).float().mean())]
    return info, metrics


if __name__ == "__main__":
    t.set_num_threads(1)
    kind = sys.argv[1]
    assert kind in ("frozen", "linear", "rectify", "wave", "sparse")
    rows = []
    for seed in SEEDS:
        m = train(kind, seed)
        for k in (2, 4, 8):
            for rho in (.6, .8, .95):
                stats, metrics = evaluate(m, k, rho)
                passed = all(v[0]<=.10 and v[1]>=.95 and v[2]>=.90 for v in metrics.values())
                rows.append(dict(seed=seed, count=k, cosine=rho, metrics=metrics,
                                 passed=passed, **stats))
                if k==2 and rho==.8:
                    print(kind, seed, passed, stats, metrics["revise_1"], flush=True)
    root = Path("runs/e03b")
    root.mkdir(exist_ok=True, parents=True)
    (root/f"{kind}.json").write_text(json.dumps(rows, allow_nan=False)+"\n")
