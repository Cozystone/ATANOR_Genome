"""E01. Fixed recipe, independent initialization seeds, fresh examples per update."""
import argparse
import json
import platform
from pathlib import Path

import torch as t
from torch import nn
from atcu import ATCU
from .world import World, metric

KINDS = ("gru", "dense", "fixed", "adaptive")
SEEDS = (61101, 61102, 61103)


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encode = nn.Linear(12, 16, bias=False)
        self.decode = nn.Linear(16, 12, bias=False)
        self.kind = kind
        if kind == "gru":
            self.cell = nn.GRU(5, 16)
        elif kind == "dense":
            self.bank = nn.Parameter(t.eye(16).repeat(5, 1, 1))
        elif kind in ("fixed", "adaptive"):
            self.cell = ATCU(5, 16, adaptive=kind == "adaptive")
        else:
            raise ValueError(kind)

    def forward(self, x, a):
        h = self.encode(x)
        if self.kind == "gru":
            h = self.cell(t.nn.functional.one_hot(a, 5).float(), h[None])[1][0]
        elif self.kind == "dense":
            for i in a:
                h = (h[:, None] @ self.bank[i]).squeeze(1)
        else:
            for i in a:
                h = self.cell(h, i)
        return self.decode(h)


def run(kind, seed):
    t.manual_seed(seed)
    model = Model(kind)
    opt = t.optim.Adam(model.parameters())
    world = World()
    row = dict(kind=kind, seed=seed, parameters=sum(p.numel() for p in model.parameters()))
    for phase, mode in enumerate(("rotate", "mixed")):
        for step in range(1000):
            x, a, z = world.sample(seed * 10000 + phase * 1000 + step, 128, 1 + step % 5, mode)
            loss = (model(x, a) - z).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with t.no_grad():
            for index, test in enumerate(("rotate", "mixed", "repeat")[:1 + 2 * phase]):
                x, a, z = world.sample(61200 + index, 2048, 40, test)
                row[f"{test}_{phase}"] = metric(model(x, a), z)
    row["pass"] = (all(row[k]["accuracy"] >= .80 and row[k]["mse"] <= .02
                       for k in ("rotate_0", "rotate_1", "mixed_1", "repeat_1"))
                   and row["rotate_1"]["accuracy"] >= row["rotate_0"]["accuracy"] - .05)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    t.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        row = run(args.kind, seed)
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(python=platform.python_version(), torch=str(t.__version__), device="cpu", rows=rows)
    (args.out / f"{args.kind}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
