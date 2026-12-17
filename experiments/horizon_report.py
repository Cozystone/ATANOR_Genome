"""Paired pulse minus zero. Pool denominators before computing rates."""

from pathlib import Path
import json
import numpy as np


def report():
    for at in (64, 128):
        probes = []
        counts = []
        for seed in (1, 2):
            pair = []
            for gear in (0, 1):
                data = json.loads(
                    Path(f"results/horizon/{seed}_{gear}_{at}.json").read_text()
                )
                pair.append(data["rows"])
                if at == 64:
                    _, minus, zero, plus, _ = np.array(data["probes"])
                    probes.extend((minus + plus) / 2 - zero)
            counts.append(np.sum(pair, 0))
        for tag, x in zip(("seed1", "seed2", "all"), [*counts, np.sum(counts, 0)]):
            print(at, tag, x[:, 0], (x[:, 1:] / x[:, :1] / [1, 7, 56]).round(5))
        if probes:
            print("forced read delta", np.mean(probes), np.min(probes), np.max(probes))


if __name__ == "__main__":
    report()
