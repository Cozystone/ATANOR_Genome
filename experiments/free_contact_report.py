import json
from pathlib import Path


def metrics(d):
    def read(k, field, col=1):
        a = d[k]["summary"][field]
        return a[col] / max(a[0], 1)

    def own(field, col=1):
        return read("volatile_own", field, col)

    def count(k):
        return d["volatile_" + k]["summary"]["first_checked_good"]

    dark = own("dark")
    return [
        dark - own("light"),
        dark - read("stable_own", "dark"),
        dark - read("irrelevant_own", "dark"),
        own("first"),
        own("checked", 2),
        own("light", 3),
        own("dark", 2) - read("volatile_near", "dark", 2),
        (count("own") - count("mask")) / 32,
    ]


limits = [0.20, 0.15, 0.15, 0.5, 0.75, 0.70, 0.15, 0.15]
if __name__ == "__main__":
    for p in sorted(Path("results/free_contact").rglob("*.json")):
        m = metrics(json.loads(p.read_text()))
        print(
            p.parent.name,
            p.stem,
            *(f"{100*x:.0f}" + ("!" if x < y else "") for x, y in zip(m, limits)),
        )
