import json
import numpy as np
import torch as t
from .feedback_audit import closed, load_net, restore_all, grid
from .continuity import reach, advance


@t.no_grad()
def run(seed, order, b, q):
    models = restore_all(seed, order)
    arms = {
        "old": None,
        "trace": load_net(seed, order, "trace_physical_feedback"),
        "persistent": load_net(seed, order, "persistent_trace_physical_feedback"),
    }
    states = {name: t.zeros(512, 16) for name in arms}
    rng = np.random.default_rng(301000 + b)
    signs = np.repeat([-1, 1], 256)
    flips = (4, 17, 28, 52)
    totals = {name: np.zeros((4, 4), int) for name in arms}
    for j in range(64):
        if j in flips:
            signs *= -1
        g = np.tile(rng.uniform(-1, 1, 256), 2)
        far = abs(g) > 0.55
        idx = 0 if not j else 1 if j in flips else 2 if j - 1 in flips else 3
        for name, net in arms.items():
            if net is None:
                ok, _, _, x = reach(*models, states[name], g, signs, q)
                states[name] = advance(models[2], states[name], x)
            else:
                ok, _, states[name] = closed(
                    models, net, b, g, signs, states[name], carry=True
                )
            totals[name][idx] += [ok.sum(), len(g), ok[far].sum(), far.sum()]
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                body=b,
                counts={k: v.tolist() for k, v in totals.items()},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for order in range(2):
        for b, q in enumerate(grid()):
            run(int(sys.argv[1]), order, b, q)
