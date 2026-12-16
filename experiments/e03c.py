"""E03-C. Frozen exponent on a long, uneven stream with an independent test seed."""
import json
from pathlib import Path
import sys
import torch as t
from .stream import world
from atcu.metric import MetricRule


def setup(seed):
    g = t.Generator().manual_seed(seed)
    x, y = world(seed, 512, 4, .8)
    # Break the equal-correlation symmetry without changing the input dimension.
    x = t.nn.functional.normalize(x+.1*t.randn(x.shape, generator=g, dtype=x.dtype), dim=-1)
    seq = t.randint(4, (128, len(x)), generator=g)
    seq[:4] = t.rand(len(x),4,generator=g).argsort(1).T
    noise = t.randn(128, len(x), 8, generator=g, dtype=x.dtype)
    return x, y, seq, noise


@t.no_grad()
def assess(rule, jitter, seed=63401):
    x, y, seq, noise = setup(seed)
    state = rule.blank(x[:, 0])
    idx = t.arange(len(x))
    results = []
    for k, i in enumerate(seq):
        if k in (15, 31, 63, 95, 127):
            y[idx, i] *= -1
        z = t.nn.functional.normalize(x[idx,i]+jitter*noise[k], dim=-1)
        state = rule.observe(state, z, y[idx,i])
        if k in (3, 15, 31, 63, 95, 127):
            pred = (x*state[0][:,None]).sum(-1)
            other = t.arange(4)[None] != i[:,None]
            results.append([k+1, float((pred[idx,i]-y[idx,i]).square().mean()),
                            float((pred[other]-y[other]).square().mean()),
                            float((pred*y>0).double().mean())])
    return results


if __name__ == "__main__":
    t.set_num_threads(1)
    if len(sys.argv)==1:
        x, y, seq, _ = setup(63400)
        w = t.linalg.pinv(x)@y[...,None]
        print("oracle", float((x@w-y[...,None]).abs().max()), "zero", y.square().mean().item(),
              "max_count", int(t.nn.functional.one_hot(seq,4).sum(0).max()))
    else:
        root = Path(sys.argv[1])
        powers = sorted({r["power"] for r in json.loads((root/"direction.json").read_text())})
        report = []
        for power in [0., -1., *powers]:
            m = MetricRule("direction")
            with t.no_grad():
                m.power.fill_(power)
            for jitter in (0., .01):
                rows = assess(m, jitter)
                passed = all(max(a,b)<=.1 and acc>=.95 for _,a,b,acc in rows)
                print(power, jitter, passed, rows[-1], flush=True)
                report.append(dict(power=power, jitter=jitter, passed=passed, history=rows))
        Path("runs").mkdir(exist_ok=True)
        Path("runs/e03c.json").write_text(json.dumps(report, allow_nan=False)+"\n")
