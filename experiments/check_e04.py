"""Audit the preregistered gates without selecting a checkpoint."""
import json
from pathlib import Path
import sys


def item_ok(values):
    return all(mse <= .10 and acc >= .95 for mse,acc in values)


def check(row, arm):
    b,a = row["before"], row["after"]
    during = row["during"]
    skill = (all(mse <= .02 and acc >= .90 for mse,acc in (b[0],a[0],a[1]))
             and a[0][1]>=b[0][1]-.05 and a[1][1]>=b[1][1]+.20)
    items = item_ok(row["initial"]) and all(item_ok(v[arm][0]) for v in during)
    items &= all(item_ok(group) for group in during[-1][arm][1:])
    return skill,items,during[-1]["drift"]>=.10


if __name__=="__main__":
    for arg in sys.argv[1:]:
        rows=json.loads(Path(arg).read_text())
        for arm in ("raw","carry"):
            gates=[check(row,arm) for row in rows]
            print(arg,arm,sum(all(g) for g in gates),gates)
