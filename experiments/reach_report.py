import json, sys
from pathlib import Path
import numpy as np

records = [
    json.loads(s) for f in sys.argv[1:] for s in Path(f).read_text().splitlines()
]
for fast in [False, True]:
    passes = []
    for order in (0, 1):
        rows = []
        good = set()
        for r in records:
            if r["fast"] != fast or r["first"] != order:
                continue
            a, b = r["stages"]
            x, y, z, w = a["trained"], a["other"], b["trained"], b["other"]
            rows.append([x, y, z, w, b["blind"], b["shuffle"]])
            if min(x, z, w) >= 0.80 and (y >= 0.8 or z - y >= 0.1) and x - w <= 0.05:
                good.add(r["seed"])
        print(fast, order, len(rows), np.round(np.mean(rows, 0), 3), good)
        passes.append(good)
    print("joint", passes[0] & passes[1])
