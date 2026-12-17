"""Aggregate fixed comparisons; never choose a checkpoint by these numbers."""

import json
from .false_report import score
from .false_taste import ROOT
from .recheck_report import summarize


def read(path):
    return json.loads((ROOT / path).read_text())


def table(arm, starts):
    def row(seed, start):
        path = f"{arm}_{seed}_{start}.json"
        entries = read(path)
        keep = read("retention_" + path)
        a = score(entries)
        eligible = [v for v in entries if "conflict" in v]
        return dict(
            seed=seed,
            start=start,
            entries=len(entries),
            conflicts=len(eligible),
            checks=sum(v["conflict"][0] for v in eligible),
            repaired=sum(v["conflict"] == [True, 1] for v in eligible),
            both=sum(
                v["conflict"] == v.get("other_law") == [True, 1] for v in eligible
            ),
            harm=sum(v["expected_harm"][0] for v in eligible),
            agreement=sum(v["agreement"][0] for v in eligible),
            inverted=sum(v["reversed"] == [True, 1] for v in eligible),
            direct=sum(v["conflict"] == [False, 1] for v in eligible),
            passes=[a[0], *keep["passes"]],
            negative_subset=score([v for v in eligible if v["expected"] < 0])[0],
            old_scores=keep["scores"],
            repeat=summarize(keep["repeat"]),
        )

    return [row(i, j) for i in [1, 2] for j in starts]


if __name__ == "__main__":
    for arm in ["independent", "state", "clock"]:
        rows = table(arm, [725300, 725400])
        print(arm)
        for r in rows:
            print(
                r["seed"],
                r["start"],
                r["conflicts"],
                r["repaired"],
                r["passes"],
                r["negative_subset"],
                r["repeat"][2][1],
            )
        print({k: sum(r[k] for r in rows) for k in list(rows[0])[2:11]})
