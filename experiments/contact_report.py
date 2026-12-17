import json
from pathlib import Path


def report(folder):
    for seed in (1, 2):
        p = Path("results", folder, f"{seed}.json")
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        for mode, arms in data.items():
            row = arms["volatile"]
            print(
                folder,
                seed,
                mode,
                [r["lives"] - r["died"] for r in arms.values()],
                row["good"],
                row["bad"],
                row.get("repaired"),
                row["after_bad_good"],
                row["after_bad"],
                row["checks"],
                row.get("flip_next"),
                row.get("flips"),
            )


if __name__ == "__main__":
    for name in ("body_only", "collected", "reassigned"):
        report(name)
        report(name + "_fresh")
