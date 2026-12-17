"""Post hoc matched intervention on one transition. No retraining."""

import json, sys
import torch as t
from .false_taste import ROOT, model, episode

if __name__ == "__main__":
    t.set_num_threads(1)
    for arm in [sys.argv[1] if len(sys.argv) > 1 else "gain"]:
        for seed in (1, 2):
            m = model(seed, arm)
            ref = model(seed, "independent")
            for key, val in m.state_dict().items():
                if not key.startswith("cell.gain."):
                    assert t.equal(
                        val, ref.state_dict()[key.replace("cell.base.", "cell.")]
                    )
            for start in [int(i) for i in sys.argv[2:]] or [724700, 724800]:
                base = json.loads((ROOT / f"{arm}_{seed}_{start}.json").read_text())
                rows = [episode(m, i, True) for i in range(start, start + 64)]
                assert all(
                    all(r[k] == v for k, v in b.items()) for r, b in zip(rows, base)
                )
                pairs = [r for r in rows if "identity" in r]
                print(
                    seed,
                    start,
                    len(pairs),
                    sum(r["identity"][0] for r in pairs),
                    sum(r["scale"] for r in pairs) / len(pairs),
                )
                (ROOT / f"{arm}_{seed}_{start}.json").write_text(json.dumps(rows))
