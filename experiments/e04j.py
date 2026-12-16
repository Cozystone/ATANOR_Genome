import json
from pathlib import Path
import torch
from .e04f import Shared, Reverse, common, fast
from .check_e04 import item_ok


def audit(seed, cls):
    x, _, y, _ = cls(seed).cues(seed+1000)
    assert torch.linalg.matrix_rank(x).min() == 4
    rule = fast(62101+(seed-64701)%3)
    state = rule.blank(x[:, 0])
    for i in (0, 1):
        state = rule.observe(state, x[:, i], y[:, i])
    scores = common(x, y, rule, state)
    return dict(seed=seed, order=cls.__name__, scores=scores,
                passed=all(item_ok(s) for s in scores))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [[audit(s, cls) for cls in (Shared, Reverse)] for s in range(64901,64907)]
    print(sum(all(r["passed"] for r in pair) for pair in rows), "/ 6")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/e04j.json").write_text(json.dumps(rows, allow_nan=False)+"\n")
