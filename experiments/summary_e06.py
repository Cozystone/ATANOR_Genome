"""Audit paired E06 results, including failures."""
import json
from pathlib import Path
from statistics import median
import sys
from .e06 import gates


def summary(root,tag):
    joint=None
    for suffix in ("long_stream","stream","varied"):
        rows=json.loads((root/f"{tag}_{suffix}.json").read_text())
        assert len(rows)==36
        for noise in (.01,.03):
            sets=[set(),set()]
            samples=[[],[],[]]
            errors=[]
            for i in range(0,len(rows),3):
                triplet=rows[i:i+3]
                if triplet[0]["noise"]!=noise:
                    continue
                assert [r["arm"] for r in triplet]==["dense","control","develop"]
                assert len({(r["seed"],r["noise"]) for r in triplet})==1
                for j,r in enumerate(triplet):
                    assert len(r["reads"])==12
                    samples[j].append(r["median_us"])
                    if j and all(gates(r,triplet[0])):
                        sets[j-1].add(r["seed"])
                errors.append(max(max(v["mse"]) for v in triplet[-1]["reads"]))
            print(tag,suffix,noise,[len(s) for s in sets],
                  [round(median(s),1) for s in samples],round(max(errors),4))
            joint=sets[-1] if joint is None else joint & sets[-1]
    print("joint",sorted(joint))


if __name__=="__main__":
    for tag in ("e06l","e06m","e06n","e06o","e06p"):
        summary(Path(sys.argv[1] if len(sys.argv)>1 else "results/e06"),tag)
