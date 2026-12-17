"""Paired state intervention. This is not a rollout or training replay."""

from pathlib import Path
import json
import torch as t
from .volatility import Controller, motions, signals
from .self_motion import remaining, command
from .ongoing import mechanics


@t.no_grad()
def paired(seed, b):
    m = Controller()
    m.load_state_dict(
        t.load(f"runs/volatility_{seed}.pt", map_location="cpu", weights_only=True)
    )
    t.manual_seed(479000 + 2 * seed + b)
    n = 4096
    u, v = t.randint(3, (2, n, 24, 1)).float() - 1
    sign = (2 * t.randint(2, (n, 1, 1)).float() - 1).expand_as(u)
    alt = sign.clone()
    alt[:, :16] = 2 * t.randint(2, (n, 16, 1)).float() - 1

    def motor(s):
        y = motions(mechanics()[b : b + 1].expand(n, -1, -1), u, v, s)
        return signals(u, y[:, :, :3], remaining(u) * v, y[:, :, 3:4])

    stable = motor(sign)
    variable = motor(alt)
    variable[:, 16:] = stable[:, 16:]
    rows = []
    for x in [stable, variable]:
        out, _ = m.cell(x)
        rows.append(command(m.first(out[:, [16, 17, 19, 23]])).abs().mean(0).flatten())
    return t.stack(rows).tolist()


if __name__ == "__main__":
    out = {}
    for s in (1, 2):
        for b in (0, 1):
            v = paired(s, b)
            out[f"{s}_{b}"] = v
            print(s, b, (t.tensor(v[1]) - t.tensor(v[0])).tolist())
    Path("results/volatility/memory.json").write_text(json.dumps(out, indent=2))
