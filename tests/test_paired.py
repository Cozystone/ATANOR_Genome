from experiments.paired_report import load
from pathlib import Path


def test_counterfactual_histories():
    root = Path("results/visual/scale")
    for ref, case in [("views", "pvhistory"), ("paired", "pvreturn")]:
        a, b = [load(root / (name + ".jsonl")) for name in (ref, case)]
        for key in a:
            for i in range(32):
                assert a[key][str(i)] == b[key][str(i)]
            assert a[key]["erase"] == b[key]["erase"]
