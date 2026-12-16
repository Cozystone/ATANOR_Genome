"""Recompute preregistered E08 verdicts from the archived readings."""
from pathlib import Path
from statistics import mean
import json
import sys
from .e08 import gates
from .e08d import gates as adapted


def verify(r):
    assert gates(r)==r["gates"]
    for k in ("dark","lit","shift","old_dark","old_lit"):
        u=r[k]
        assert len(u["by"])==(20 if k.startswith("old") else 4)
        assert abs(mean(u["by"])-u["success"])<1e-6
        assert u["early"]<=u["success"]+1e-6
    return all(gates(r).values())


def summarize(rows):
    for arm in ("home","changed","back"):
        values=[r[arm]["dark"]["success"] for r in rows]
        print(arm, "min/mean",min(values),mean(values))
    print("mean stale, 4, 16, 32, final, shuffled")
    print([round(mean(v),4) for v in zip(*[[r["stale"],*r["curve"].values(),
             r["changed"]["dark"]["success"],r["shuffled"]] for r in rows])])
    print("widths",sorted(set(tuple(r["widths"]) for r in rows)))


def audit(root,tag,start,n):
    rows=[json.loads((root/f"{tag}_{s}.json").read_text()) for s in range(start,start+n)]
    if isinstance(rows[0],dict):
        rows=[[r] for r in rows]
    for j,arm in enumerate(zip(*rows)):
        misses={}
        for seed,r in enumerate(arm,start):
            assert r["seed"]==seed
            if "home" in r:
                for k in ("home","changed","back"):
                    verify(r[k])
                assert adapted(r)==r["gates"]
                if "random" in r:
                    assert r["random"]==bool(j) and all(sum(v)==128 for v in r["counts"])
            else:
                verify(r)
            failures=[k for k,v in r["gates"].items() if not v]
            if failures:
                misses[seed]=failures
        print(tag,j,n-len(misses),"/",n,misses)
        if "curve" in arm[0]:
            summarize(arm)


if __name__=="__main__":
    root=Path(sys.argv[1] if len(sys.argv)>1 else "results/e08")
    for i,letter in enumerate(("","b","c","d","e","f","g","h")):
        audit(root,"e08"+letter,80001+100*i,12 if i==7 else 6)
    audit(root,"e08b_base",80101,6)
    from .e08i import gates_i,passed
    stress=[json.loads((root/f"e08i_{s}.json").read_text()) for s in range(80801,80807)]
    for seed,r in enumerate(stress,80801):
        assert seed==r["seed"] and gates_i(r)==r["passed"]
        verify(r["home"])
        assert len(r["blocks"])==len({tuple(v["order"]) for v in r["blocks"]})==9
        for b in r["blocks"]:
            assert sorted(b["order"])==list(range(4)) and sum(b["counts"])==128
            assert all(i!=j for i,j in enumerate(b["order"]))
    blocks=[b for r in stress for b in r["blocks"]]
    print("I",sum(r["passed"] for r in stress),"/ 6",sum(passed(b) for b in blocks),"/54")
    print("I stale, adapted, opposite",*[mean(b[k] if k!="dark" else b[k]["success"] for b in blocks)
                                      for k in ("stale","dark","opposite")])
