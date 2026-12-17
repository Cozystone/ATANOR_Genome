import json
import sys
from pathlib import Path

import torch as t

from .self_monitor import (
    Loop,
    advance,
    batch,
    dot,
    learn,
    normalize,
    stats,
    swap,
    train,
)


@t.no_grad()
def compare(seed, m, direct, zero):
    t.manual_seed(890000 + seed)
    law, w, _h = batch(m, 4096, zero=zero)
    r = normalize(t.randn_like(w), dim=-1)

    def err(x):
        return (x - law).square().mean(1)

    out = {
        "before": err(w).mean().item(),
        "random": err(learn(w, r, dot(law, r))).mean().item(),
    }
    errors = []
    for name, net in (("forecast", m), ("direct", direct)):
        _, _, ctx = batch_for_history(seed, net, zero)
        e = net.estimate(ctx, w)
        a, h1, _ = advance(net, law, w, ctx, e)
        b, _, _ = advance(net, law, w, ctx, swap(e))
        c, _, _ = advance(net, law, a, h1, net.estimate(h1, a))
        d, _, _ = advance(net, law, a, h1, e)
        out[name] = {
            "first": err(a).mean().item(),
            "second": err(c).mean().item(),
            "swap_cost": stats(err(b) - err(a)),
            "refresh": stats(err(d) - err(c)),
        }
        errors.append((err(a), err(c)))
    out["direct_minus_forecast"] = [stats(b - a) for a, b in zip(*errors)]
    return out


def batch_for_history(seed, net, zero):
    t.manual_seed(890000 + seed)
    return batch(net, 4096, zero=zero)


if __name__ == "__main__":
    t.set_num_threads(1)
    i = int(sys.argv[1])
    m = Loop()
    m.load_state_dict(t.load(f"runs/self_monitor_{i}.pt", weights_only=True))
    direct = train(i, direct=True)
    results = {str(z): compare(i, m, direct, z) for z in (False, True)}
    print(i, results)
    Path(f"results/self_monitor/direct_{i}.json").write_text(
        json.dumps(results, indent=2)
    )
    t.save(direct.state_dict(), f"runs/direct_{i}.pt")
