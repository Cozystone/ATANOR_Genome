import sys, json
from pathlib import Path
import torch as t
from .free_assay import life, summarize, load
from .recheck import run
from .rest_motor import alphabet
from .free_contact_report import metrics, limits

if __name__ == "__main__":
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    m = load(seed, "history2")
    m.pulses = alphabet()
    m.load_state_dict(
        t.load(
            f"runs/independent_contact_{seed}.pt", map_location="cpu", weights_only=True
        )
    )
    root = Path("results/recheck")
    if "view" in sys.argv:
        life(m, 724100, "volatile", live=True)
        sys.exit()
    for start in (724100, 724200):
        rows = run(m, start, depth=4)
        (root / f"confirm_{seed}_{start}.json").write_text(json.dumps(rows))
    for start in (724100, 724200):
        d = {}
        for reg, mode in [
            ("volatile", "own"),
            ("stable", "own"),
            ("irrelevant", "own"),
            ("volatile", "near"),
            ("volatile", "mask"),
        ]:
            lives = [life(m, i, reg, mode) for i in range(start, start + 32)]
            d[reg + "_" + mode] = dict(summary=summarize(lives), lives=lives)
        (root / f"baseline{seed}b{start}.json").write_text(json.dumps(d))
        print(
            seed,
            start,
            [round(x, 3) for x in metrics(d)],
            all(x >= y for x, y in zip(metrics(d), limits)),
            flush=True,
        )
