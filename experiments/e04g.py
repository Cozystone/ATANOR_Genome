"""Matched replication driver."""
import sys
import json
from pathlib import Path
from .e04f import replication
from .check_e04 import check

if __name__=="__main__":
    seed=int(sys.argv[1])
    arm=sys.argv[2]
    assert arm in ("base","isometry")
    rows=[]
    for reverse in (False,True):
        r=replication(seed,reverse,arm,3000)
        print(seed,arm,reverse,check(r,"common"),round(r["during"][-1]["drift"],3),flush=True)
        rows.append(r)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e04g_{arm}_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
