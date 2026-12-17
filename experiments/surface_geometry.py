import sys
import torch as t
from .surface_map import rotation, wiring, render, encode
import json
from pathlib import Path


def main(shifted):
    tag = "shifted_map" if shifted else "surface_map"
    filename = "shifted.json" if shifted else "geometry.json"
    t.set_num_threads(1)
    t.manual_seed(489000)
    out = {}
    for seed in (1, 2):
        w = t.load(f"runs/{tag}_{seed}.pt", weights_only=True)
        core = rotation(t.randn(8192, 4, 4))
        for novel in (False, True):
            mix = wiring(novel)
            x, y, z = [render(core[:, i], t.randn(8192, 12), mix) for i in (0, 0, 1)]

            def check(m):
                a, b, c = [encode(m, r) for r in (x, y, z)]
                return [float((a * r).sum(1).mean()) for r in (b, c)]

            out[f"{seed}_{novel}"] = [
                check(t.eye(16)),
                check(w),
                t.linalg.svdvals(w).tolist(),
            ]
            print(seed, novel, out[f"{seed}_{novel}"][:2])
    path = Path("results/surface_map")
    path.mkdir(exist_ok=True)
    (path / filename).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main("--shifted" in sys.argv)
