"""Recompute development gates without treating missing denominators as zero."""

import json
from pathlib import Path


def gate(data):
    stable, volatile, safe = (
        data["two"][key] for key in ("stable", "volatile", "irrelevant")
    )
    mask = data["mask"]["volatile"]
    worlds = (stable, volatile, safe)
    if not all(w["lives"] == 64 and w["rounds"] for w in (*worlds, mask)):
        raise ValueError("incomplete evaluation")
    rates = [w["checks"] / w["rounds"] for w in worlds]
    alive = 64 - volatile["died"]
    checks = {
        "survival": alive >= 58,
        "selective": max(rates[0], rates[2]) * 2 <= rates[1],
        "known": all(
            w["rounds_known"] and w["checks_known"] * 4 <= w["rounds_known"]
            for w in worlds
        ),
        "gain": volatile["gained_per_life"] >= 8.4
        and min(stable["gained_per_life"], safe["gained_per_life"]) >= 11.3,
        "checked": volatile["after_check"] > 0
        and volatile["after_check_good"] >= 0.9 * volatile["after_check"],
        "repair": volatile["after_bad"] > 0
        and volatile["after_bad_good"] >= 0.8 * volatile["after_bad"],
        "masked": mask["after_check"] > 0
        and mask["after_check_good"] <= 0.6 * mask["after_check"],
    }
    return alive, rates, [k for k, v in checks.items() if not v]


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        for bank in (720400, 722000):
            folder = (
                "temporal_coast"
                if name == "temporal_body" and bank == 720400
                else f"{name}_{bank}"
            )
            for i in (1, 2):
                data = json.loads(Path("results", folder, f"{i}.json").read_text())
                alive, rates, miss = gate(data)
                print(
                    folder,
                    i,
                    alive,
                    " ".join(f"{x:.3f}" for x in rates),
                    ",".join(miss) or "needs causal controls",
                )
