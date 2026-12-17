"""Summarize matched forks, missing meals and paired private interventions."""

import json
from pathlib import Path

import numpy as np


def summary(data):
    pairs = data["pairs"]
    valid = [p for p in pairs if p]
    result = {"eligible": len(valid), "starts": len(pairs)}
    for name in valid[0] if valid else []:
        kinds = [(p["as_it_fell"][0], p[name][0]) for p in valid]
        result[name] = {
            "good": sum(p[name][1] for p in valid),
            "both_good": sum(p[name][1] * p["as_it_fell"][1] for p in valid),
            "changed": sum(a != b and None not in (a, b) for a, b in kinds),
            "kept": sum(a == b and a is not None for a, b in kinds),
        }
    return result


def interval(values):
    x = np.array(values)
    means = x[np.random.default_rng(3490).integers(len(x), size=(5000, len(x)))].mean(1)
    return np.round([x.mean(), *np.quantile(means, [0.025, 0.975])], 5).tolist()


def compare(data, other):
    # Each development start counts once, including those with no observations.
    a = data["raw_full_random"]
    out = {}
    for k, rows in [("direct", other["raw_full_random"])] + [
        (k, data["raw_" + k + "_random"]) for k in ("exchange", "base", "stale")
    ]:
        out[k] = interval(
            [
                (
                    u["shown_good"] / max(1, u["shown"])
                    - v["shown_good"] / max(1, v["shown"])
                )
                for u, v in zip(a, rows, strict=True)
            ]
        )
    out["exchange_mse_minus_own"] = interval(
        [(r["other_loss"] - r["own_loss"]) / r["errors"] for r in a]
    )
    return out


if __name__ == "__main__":
    import sys

    root = Path(
        "results/social_closed"
        if "--closed" in sys.argv
        else "results/social_corrected"
    )
    for i in (1, 2):
        data, direct = [
            json.loads((root / f"{i}_{j}.json").read_text()) for j in (0, 1)
        ]
        print(i, summary(data))
        for key, r in data.items():
            if key.startswith("full_"):
                print(
                    key,
                    r["shown_good"],
                    r["shown"],
                    r["unshown_good"],
                    r["unshown"],
                    r["saw_fail_avoided"],
                    r["saw_fail"],
                )
        if "raw_stale_random" in data:
            print(compare(data, direct))
