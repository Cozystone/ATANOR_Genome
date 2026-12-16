"""Audit the registered bounds, using either archived or independently generated files."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv)>1 else "results")
base = root/"e03" if (root/"e03/e03c.json").exists() else root


def read(path):
    return json.loads(path.read_text())


def passed(m):
    return all(error <= .1 and sign >= .95 and mixed >= .90 for error, sign, mixed in m.values())


for folder, variants in (("e03", ("delta", "rate", "diagonal", "inverse", "direction")),
                         ("e03b", ("linear", "frozen", "rectify", "wave", "sparse"))):
    for name in variants:
        rows = read(root/folder/f"{name}.json")
        assert len(rows) == (9 if name in ("delta","inverse") else 27)
        assert all(len(r["metrics"]) == 2*r["count"] and r["passed"] == passed(r["metrics"]) for r in rows)
        print(folder, name, sum(r["passed"] for r in rows), "/", len(rows))
        if name == "sparse":
            pairs = [r for r in rows if r["count"]==2 and r["cosine"]==.8]
            print("sparse pair active zeros", [r["zero_fraction"] for r in pairs])

for path in sorted(base.glob("e03*.json")):
    rows = read(path)
    print(path.name, end=" ")
    for row in rows:
        assert [h[0] for h in row["history"]] == [4,16,32,64,96,128]
        ok = all(max(a,b)<=.10 and acc>=.95 for _,a,b,acc in row["history"])
        assert row["passed"] == ok
        print(int(ok),end="")
    print()
