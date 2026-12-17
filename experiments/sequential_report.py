"""Sequential comparisons on identical target streams."""

import numpy as np
from .latency_report import load

WINDOWS = [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]


def rates(name):
    x, _ = load(name)
    reference, _ = load("instant")
    np.testing.assert_array_equal(x[:, :, 0], reference[:, :, 0])
    values = []
    for l, r in WINDOWS:
        z = x[:, l:r].sum(1)
        values.append(z[:, 2] / z[:, 0])
    means = np.mean(values, axis=1)
    print(name, means.round(4), "late cells", values[2].round(4))
    return means


def passed(instant, delay, old, lag):
    return bool(
        (instant >= old - 0.03).all()
        and delay[2] >= max(0.75, instant[2] - 0.05, lag[2] + 0.10)
    )


if __name__ == "__main__":
    old, lag = rates("instant"), rates("delay")
    same = rates("seq_curved_instant")
    after = rates("seq_slow_instant")
    new = rates("seq_slow_delay")
    print(
        "sequential tradeoff",
        abs(same[2] - old[2]) <= 0.03
        and same[2] - after[2] >= 0.10
        and new[2] - lag[2] >= 0.10,
    )
    for branch in ("seq_conditioned", "seq_protected"):
        instant = rates(branch + "_instant")
        delay = rates(branch + "_delay")
        print(branch, "joint", passed(instant, delay, old, lag))


def decompose(old, one, two, both):
    interaction = both - one - two + old
    return one - old + interaction / 2, two - old + interaction / 2, interaction


if __name__ == "__main__":
    for suffix in ("instant", "delay"):

        def late(prefix):
            x, _ = load(prefix + suffix)
            v = x[:, 96:128].sum(1)
            return v[:, 2] / v[:, 0]

        inputs = [late(p) for p in ("", "part1_", "part2_", "seq_slow_")]
        first, last, interaction = decompose(*inputs)
        print(suffix, "old second last both", np.mean(inputs, 1).round(4))
        print(
            "marginal second last interaction",
            np.mean([first, last, interaction], 1).round(4),
        )
        print("cells", np.array([first, last]).round(4))
        if suffix == "instant":
            total = (inputs[3] - inputs[0]).mean()
            print(
                "localized second",
                first.mean() / total >= 0.75 and (first < last).all(),
            )
            print(
                "localized last", last.mean() / total >= 0.75 and (last < first).all()
            )

if __name__ == "__main__":
    results = []
    for branch in ("seq_retain", "seq_uniform", "seq_conditioned"):
        instant = rates(branch + "_instant")
        delay = rates(branch + "_delay")
        print(branch, "joint", passed(instant, delay, old, lag))
        results.append(np.array([instant[2], delay[2]]))
    candidate, control, previous = results
    print(
        "selective benefit",
        candidate.min() >= control.min() + 0.02
        and (candidate >= previous - 0.03).all(),
    )

if __name__ == "__main__":
    scores = []
    for branch in ("seq_ticks", "seq_pool"):
        instant = rates(branch + "_instant")
        delay = rates(branch + "_delay")
        print(branch, "joint", passed(instant, delay, old, lag))
        scores.append(min(instant[2], delay[2]))
    print("timing benefit", scores[0] >= scores[1] + 0.02)

if __name__ == "__main__":
    scores = []
    for branch in ("seq_within", "seq_withinpool", "seq_flatten"):
        instant = rates(branch + "_instant")
        delay = rates(branch + "_delay")
        x, rows = load(branch + "_delay")
        s = np.array([r["suffix"] for r in rows])
        np.testing.assert_array_equal(s[:, :, :, 3], x[:, 64:128, 1:])
        for l, r in ((64, 72), (96, 128)):
            print(
                l,
                "feasible",
                (s[:, l - 64 : r - 64, 1].sum(1) / x[:, l:r, 0].sum(1)[:, None])
                .mean(0)
                .round(4),
            )
        print(branch, "joint", passed(instant, delay, old, lag))
        scores.append(min(instant[2], delay[2]))
    print("within timing benefit", scores[0] >= scores[1] + 0.02)

if __name__ == "__main__":
    scores = []
    for branch in ("seq_carry", "seq_carrypool"):
        instant = rates(branch + "_instant")
        delay = rates(branch + "_delay")
        print(branch, "joint", passed(instant, delay, old, lag))
        scores.append(min(instant[2], delay[2]))
    print("continuous timing benefit", scores[0] >= scores[1] + 0.02)
