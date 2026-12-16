"""Print order-specific and seed-paired E04 verdicts. F onward only."""
import json
from pathlib import Path
import sys
from .check_e04 import check


def assess(root, prefix, start, count=6):
    pairs = []
    for seed in range(start,start+count):
        rows = json.loads((root/f"{prefix}_{seed}.json").read_text())
        assert [r["reverse"] for r in rows] == [False,True]
        for row in rows:
            assert row["seed"]==seed and len(row["during"])==4
            if "mixed" in prefix:
                assert "projection_error" in row
        pairs.append(rows)
    for arm in ("raw","common"):
        ok=set()
        passed=0
        reasons=[]
        for pair in pairs:
            flags=[]
            for r in pair:
                gates=(*check(r,arm),r.get("projection_error",0)<=.10)
                passed+=int(all(gates))
                flags.append(all(gates))
                if not all(gates):
                    reasons.append(str(r["seed"])+("R" if r["reverse"] else "F")+
                                   ":"+"".join(k for k,g in zip("MIDP",gates) if not g))
            if all(flags):
                ok.add(pair[0]["seed"])
        print(prefix,arm,passed,"/",2*count,"paired",len(ok),"/",count,
              " ".join(reasons) if arm=="common" else "")
    gap=max(d["gap"] for pair in pairs for r in pair for d in r["during"])
    assert gap<=1e-8
    return ok


if __name__=="__main__":
    root=Path(sys.argv[1] if len(sys.argv)>1 else "results/e04")
    for label in ("e04f","e04g_base","e04g_isometry"):
        assess(root,label,64701)
    for label in ("isometry","learned"):
        a=assess(root,"e04h_"+label+"_reversible",64801)
        b=assess(root,"e04h_"+label+"_mixed",64801)
        print("both worlds and orders",label,sorted(a&b))
    assess(root,"e04h_base_mixed",64801)
    for label in ("folded", "base", "learned"):
        a = assess(root, "e04i_"+label+"_reversible", 64901)
        b = assess(root, "e04i_"+label+"_mixed", 64901)
        print("I both worlds and orders", label, sorted(a & b))

    from .e04k import verdict
    both = set(range(65001,65007))
    for world in ("mixed","reversible"):
        ok = set()
        rows_all = []
        for s in range(65001,65007):
            pair = json.loads((root/f"e04k_{world}_{s}.json").read_text())
            assert [r["reverse"] for r in pair]==[False,True]
            assert all(r["seed"]==s and len(r["paths"])==5 for r in pair)
            if all(all(verdict(r)) for r in pair):
                ok.add(s)
            rows_all.extend(pair)
        both &= ok
        print(world, "I, paths, skip fails", [sum(col) for col in zip(*(verdict(r) for r in rows_all))],
              "paired",sorted(ok))
        print("misses", [(r["seed"],r["reverse"],verdict(r)) for r in rows_all if not all(verdict(r))])
    print("K both", sorted(both))
