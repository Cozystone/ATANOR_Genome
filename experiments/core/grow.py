"""Grow one base-form being in a world through the one-tick boundary, and read it on held lives.

    python -m experiments.core.grow 1 stable 4000        # seed, contact-world regime, lives
Prints one line per 250 lives. Saves the being under runs/ (not in git) and the counts under experiments/core/out/.
"""

import json
import sys
import time
from pathlib import Path
import torch
from ..contact_stream import run
from ..contact_world.world import ContactWorld
from ..contact_world.evaluator import tally, pool
from .base import Core

torch.set_num_threads(1)
KEYS = ("lives", "died", "ticks", "good", "bad", "checks", "timeout", "gained")


def life(core, world, seed):
    core.begin()
    run(world, seed, core.decide, core.observe_result)
    core.end()
    return tally(world)


def read(core, regime, seeds, mode):
    """Held lives with learning off. mode: own | shuffle | random."""
    keep = core.mode, core.learn
    core.mode, core.learn = mode, False
    world = ContactWorld(regime)
    c = pool([life(core, world, s) for s in seeds])
    core.mode, core.learn = keep
    return {k: c[k] for k in KEYS}


def grow(seed, regime, lives, first=8700000, tag="base", use_next=True, plan="far"):
    core = Core(seed, plan=plan)
    core.use_next = use_next
    world = ContactWorld(regime)
    out = Path(__file__).with_name("out")
    out.mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)
    rows, block, t0 = [], [], time.time()
    for i in range(lives):
        block.append(life(core, world, first + seed * 100000 + i))
        if len(block) == 250:
            c = pool(block)
            rows.append({k: c[k] for k in KEYS})
            print(i + 1, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()},
                  round(core.err, 3), round(time.time() - t0), flush=True)
            block = []
    core.save(f"runs/core_{tag}_{regime}_{seed}.pt")
    held = range(8900000, 8900128)
    result = dict(seed=seed, regime=regime, lives=lives, growth=rows,
                  held={m: read(core, regime, held, m) for m in ("own", "shuffle", "random")})
    if plan == "imagine":
        core.blind = True
        result["held"]["blind"] = read(core, regime, held, "own")
        core.blind = False
    (out / f"{tag}_{regime}_{seed}.json").write_text(json.dumps(result, indent=1) + chr(10))
    print(json.dumps(result["held"]), flush=True)


if __name__ == "__main__":
    grow(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), tag=sys.argv[4] if len(sys.argv) > 4 else "base",
         use_next="nonext" not in sys.argv, plan="imagine" if "imagine" in sys.argv else "far")
