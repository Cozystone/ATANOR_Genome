"""Test the exact same checkpoint on earlier tasks."""

import sys, json
import torch as t
from .false_taste import model, ROOT
from .free_assay import life, summarize
from .free_contact_report import metrics, limits
from .recheck import initial, fork
from .recheck_report import summarize as repeats, check


@t.no_grad()
def run(arm, seed, start):
    m = model(seed, arm)
    rows = []
    for i in range(start, start + 64):
        u = initial(m, i)
        rows.append(
            None if not u else {f"0_0_{k}": fork(m, u, i, 0, 0, k) for k in range(3)}
        )
    s = repeats(rows)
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
    scores = metrics(d)
    print(arm, seed, start, check(s), s[:3], [round(x, 2) for x in scores], flush=True)
    (ROOT / f"retention_{arm}_{seed}_{start}.json").write_text(
        json.dumps(
            dict(
                repeat=rows,
                original=d,
                scores=scores,
                passes=[check(s), all(x >= y for x, y in zip(scores, limits))],
            )
        )
    )


if __name__ == "__main__":
    t.set_num_threads(1)
    for start in [int(j) for j in sys.argv[3:]] or [724500, 724600]:
        run(sys.argv[1], int(sys.argv[2]), start)
