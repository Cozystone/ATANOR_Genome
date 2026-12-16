"""Recompute E07 gates from archived per-seed measurements."""
import json
from pathlib import Path
import sys
from .e07 import ok
from .e07b import gates
from .e07g import passed
from .e07h import gates_h


def check(tag,r):
    p=r["phases"]
    assert [[v["n"] for v in phase] for phase in p]==[[6],[6,9],[6,9,12]]
    result=gates(p)
    if tag=="e07f":
        d=r["transfer"]
        result["transfer"]=d["learned"]<=.1 and min(d["random"],d["raw"])>=.5
    if tag=="e07g":
        result["online"]=passed(r["online"])
    if "reads" in r:
        assert [v["step"] for v in r["reads"]]==[32,128,512]
        assert len(r["end"])==3
        result.update(gates_h(r))
    assert r["gates"]==result
    return [k for k,v in result.items() if not v]


def audit(root):
    first=json.loads((root/"e07.json").read_text())
    assert len(first)==12
    print("e07",sum(ok(a) and not ok(b) for a,b in zip(first[::2],first[1::2])),"/6")
    for i,letter in enumerate("bcdefghi",1):
        for suffix in (("","_base") if letter in "cde" else ("",)):
            tag="e07"+letter+suffix
            count=12 if letter=="i" else 6
            failures={}
            rows=[]
            for j in range(count):
                seed=70001+i*100+j
                r=json.loads((root/f"{tag}_{seed}.json").read_text())
                assert r["seed"]==seed
                bad=check(tag,r)
                if bad:
                    failures[seed]=bad
                rows.append(r)
            print(tag,count-len(failures),"/",count,failures)
            if "reads" in rows[0]:
                for key in ("learned","raw","random","shuffled","drift"):
                    v=[r["reads"][-1][key] for r in rows]
                    print(key,min(v),max(v))


if __name__=="__main__":
    audit(Path(sys.argv[1] if len(sys.argv)>1 else "results/e07"))
