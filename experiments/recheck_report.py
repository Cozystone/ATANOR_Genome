import json
from pathlib import Path


def summarize(rows, move=0, extra=0):
    valid = [r for r in rows if r is not None]

    def part(k):
        a = [r[f"{move}_{extra}_{k}"] for r in valid]
        return (
            sum(x > 0 for x, _y, _z in a),
            sum(x == k and y == "good" for x, y, _z in a),
            sum(x > k for x, _y, _z in a),
        )

    return len(valid), part(0), part(1), part(2)


def check(s):
    n, a, b, c = s
    return (
        n >= 48
        and a[1] >= 0.75 * n
        and b[0] - a[0] >= 0.15 * n
        and b[1] >= 0.50 * n
        and max(a[2], b[2]) <= 0.10 * n
    )


if __name__ == "__main__":
    for p in sorted(Path("results/recheck").glob("*_*.json")):
        rows = json.loads(p.read_text())
        s = summarize(rows)
        print(p.stem, *s, check(s), "extra", summarize(rows, extra=120)[2:])
