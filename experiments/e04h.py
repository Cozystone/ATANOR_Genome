from pathlib import Path
import sys
import json
from .e04f import replication
from .check_e04 import check


if __name__=="__main__":
    seed=int(sys.argv[1])
    arm=sys.argv[2]
    assert arm in ("base","isometry","learned")
    mixed=sys.argv[3]=="mixed"
    rows=[]
    for reverse in (False,True):
        row=replication(seed,reverse,arm,mixed=mixed)
        print(seed,arm,mixed,reverse,check(row,"common"),round(row.get("projection_error",0),4),flush=True)
        rows.append(row)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e04h_{arm}_{sys.argv[3]}_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
