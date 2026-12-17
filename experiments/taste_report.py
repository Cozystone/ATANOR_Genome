from pathlib import Path
import json


def show(folder):
    for seed in (1, 2):
        p = Path("results", folder, f"{seed}.json")
        if not p.exists():
            continue
        results = json.loads(p.read_text())
        print(folder, seed)
        for arm, regimes in results.items():
            for world, r in regimes.items():
                print(
                    arm,
                    world,
                    r["lives"] - r["died"],
                    round(r["checks"] / r["rounds"], 3),
                    round(r["checks_known"] / max(1, r["rounds_known"]), 3),
                    r["after_check_good"],
                    r["after_check"],
                    r["checks"],
                    round(r["gained_per_life"], 2),
                )


if __name__ == "__main__":
    import sys

    for folder in sys.argv[1:]:
        show(folder)
