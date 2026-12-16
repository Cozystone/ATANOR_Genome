"""Review E05 archived gates or fresh runs."""
import sys
import json
from pathlib import Path
from .e05 import gates


def review(root):
    def load(name):
        return json.loads((root/(name+".json")).read_text())
    passed = []
    for seed in range(65101,65107):
        pair = load(f"e05_{seed}")
        assert [r["reverse"] for r in pair]==[False,True]
        assert all(len(r["growth"])==4 and r["seed"]==seed for r in pair)
        if all(all(gates(r)) for r in pair):
            passed.append(seed)
    cpu = load("e05_cpu")["rows"]
    assert len(cpu)==6 and all(r["gap"]<=1e-8 for r in cpu)
    for d in (512,1024):
        r = next(v for v in cpu if v["width"]==d)
        assert all(r[k][1]<r[k][0] for k in ("bytes","median_us"))
    deployment = load("e05b")
    assert len(deployment)==18 and all(r["gap"]<=1e-9 and r["negative"]>1e-6 for r in deployment)
    print("ABAB paired",passed,"CPU and deployment passed")
    assert len(passed)>=5


if __name__=="__main__":
    review(Path(sys.argv[1] if len(sys.argv)>1 else "results/e05"))
