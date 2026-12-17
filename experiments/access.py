"""Probe both recalled vectors, never feeding fitted predictions back."""

import torch as t
import json, sys
from pathlib import Path
from .combinations import trial


def run(seed, gear):
    rows = []
    weights = []

    def probe(i, h, w, signs, decide, pos, zero):
        if i == 63:
            weights.append(w.clone())

        def read(weights):
            return decide((h * weights[:, :, None]).sum(1), pos, zero)[:512].flatten()

        idx = t.arange(len(h)) // 256 % 2
        one = t.nn.functional.one_hot(idx, 2).float()
        pred = t.stack([read(one), read(1 - one), read(weights[0]), read(w)], 1)
        y = t.tensor(signs).flatten().float()
        rows.append(t.cat([h[:512].flatten(1), pred, y[:, None]], 1))

    trial(seed, gear, mode="clean_views", audit=probe)
    a = t.stack(rows).reshape(3, 4, 2, 256, -1).permute(0, 2, 3, 1, 4)
    results = []
    for phase in a:
        out = []
        for order in phase:
            train, test = order.flatten(0, 1).chunk(2)
            x = train[:, :32].double()
            beta = t.linalg.solve(x.T @ x + t.eye(32), x.T @ train[:, -1].double())
            y = test[:, -1]
            pred = (test[:, :32].double() @ beta).sign()
            out.append(
                [
                    *(order[:, :, 32:36] == order[:, :, 36:])
                    .float()
                    .mean((0, 1))
                    .tolist(),
                    float((pred == y).float().mean()),
                    float((test[:, 32] == y).float().mean()),
                ]
            )
        results.append(out)
    folder = Path("results/access")
    folder.mkdir(exist_ok=True)
    (folder / f"{seed}_{gear}.json").write_text(json.dumps(results))
    print(seed, gear, t.tensor(results).mean(1), flush=True)


if __name__ == "__main__":
    with t.no_grad():
        for gear in (0, 1):
            run(int(sys.argv[1]), gear)
