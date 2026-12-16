from pathlib import Path
import json
from statistics import mean
import sys
from .e09 import metrics,passed
from .e09e import gates
from .e09l import strict


def audit(root,tag,start,n=6):
    rows=[json.loads((root/f"{tag}_{s}.json").read_text()) for s in range(start,start+n)]
    for s,r in enumerate(rows,start):
        assert r["seed"]==s
    if "online" in rows[0]:
        assert all(len(r[k])==10 and all(len(b["errors"])==128 for b in r[k])
                   for r in rows for k in ("online","frozen"))
        print(tag,sum(passed(r) for r in rows),"/",n,
              [round(mean(col),4) for col in zip(*(metrics(r) for r in rows))])
    else:
        evaluate=strict if "snack" in rows[0] else gates
        for r in rows:
            assert r["gates"]==evaluate(r)
            for cond in ("normal","swap"):
                assert sum(r[cond][k]["n"] for k in ("hidden","known","opaque","both"))==128*128
        print(tag,sum(all(evaluate(r).values()) for r in rows),"/",n,
              [round(mean(r["normal"][k]["view"] for r in rows),4)
               for k in ("hidden","known","opaque")],
              round(mean(r["normal"]["whole"] for r in rows),4))


if __name__=="__main__":
    root=Path(sys.argv[1] if len(sys.argv)>1 else "results/e09")
    for i,label in enumerate(("","b","c","d","dr","e","f","g","h")):
        audit(root,"e09"+label,90001+i*100)
    audit(root,"e09h_conflict",90801)

    for tag,start in (("e09i",90901),("e09j",91001),("e09k",91101)):
        for world in ("","_conflict"):
            audit(root,tag+world,start)
            if tag!="e09i":
                audit(root,tag+world+"_fast",start)
    audit(root,"e09l",91201)

    for tag,start in (("e09m",91301),("e09m_fast",91301),("e09n",91401),("e09n_fixed",91401)):
        audit(root,tag,start)
        rows=[json.loads((root/f"{tag}_{s}.json").read_text()) for s in range(start,start+6)]
        print("paired, hidden meal, swapped meal, forced snack meal, forced whole",
              *[round(mean(r[mode]["hidden"][k] if k=="meal" else r[mode][k] for r in rows),4)
                for mode,k in (("normal","paired"),("normal","meal"),("swap","meal"),
                               ("snack","meal"),("snack","whole"))])
