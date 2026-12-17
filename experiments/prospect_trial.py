"""All scores computed outside actor. No terminal feedback or event labels."""

import sys, json
from pathlib import Path
import numpy as np
from .stream_live import load
from .stream_prospect import Prospect, Joint, Context, Further, Aligned
from .contact_stream import run
from .contact_world.world import ContactWorld


def trial(seed, arm, start):
    w = ContactWorld()
    m = (Joint if arm == "joint" else Prospect)(
        load(f"runs/stream_continued_{seed}.npz"), arm
    )
    if arm == "context":
        m = Context(m.model)
    if arm == "further":
        m = Further(m.model)
    if arm == "aligned":
        m = Aligned(m.model)
    rows = []
    length = 288 if arm in ("joint", "grown", "context", "further", "aligned") else 96
    for i in range(length):
        if i == length - 32 and arm in (
            "joint",
            "grown",
            "context",
            "further",
            "aligned",
        ):
            np.savez(
                (
                    f"runs/prospect_{seed}.npz"
                    if arm == "grown"
                    else f"runs/{arm}_prospect_{seed}.npz"
                ),
                future=getattr(m, "future", []),
                metric=getattr(m, "metric", []),
                prec=getattr(m, "prec", []),
                assoc=getattr(m, "map", []),
                inverse=getattr(m, "p", []),
                w=m.model.w,
                p=m.model.p,
                quad=m.model.quad,
                energy=m.model.energy,
                fast=m.model.fast,
                n=m.model.n,
                rng=json.dumps(m.model.rng.bit_generator.state),
                mass=m.mass,
                s=m.s,
                ss=m.ss,
            )
        if arm == "aligned":
            m.previous = None
        if arm == "further":
            m.elig = None
        if arm in ("context", "further", "aligned"):
            m.h.fill(0)
        ticks = run(w, start + i, m.decide, m.update)
        events = [e for e in w._log if e["type"] == "fruit"]
        rows.append(
            [
                ticks,
                sum(e["change"] > 0 for e in events),
                sum(e["change"] < 0 for e in events),
                sum(e["type"] == "bud" for e in w._log),
                int(w._h.dead),
            ]
        )
    out = Path("results/prospect")
    out.mkdir(exist_ok=True)
    (out / f"{arm}_{seed}_{start}.json").write_text(json.dumps(rows))
    print(seed, arm, np.sum(rows[:-32], 0), np.sum(rows[-32:], 0), flush=True)


if __name__ == "__main__":
    trial(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
