import json
from pathlib import Path
import numpy as np


def load(name):
    rows = [
        json.loads(l)
        for l in Path(f"results/trust/{name}.jsonl").read_text().splitlines()
    ]
    assert [(r["bank"], r["seed"], r["body"]) for r in rows] == [
        (24000, s, b) for s in (1, 2) for b in (0, 1)
    ]
    return np.array([r["rows"] for r in rows])[:, :, 0], rows


if __name__ == "__main__":
    x, r = load("delay")
    y, _ = load("instant")
    np.testing.assert_array_equal(x[:, :64], y[:, :64])
    np.testing.assert_array_equal(x[:, :, 0], y[:, :, 0])
    s = np.array([a["suffix"] for a in r])
    np.testing.assert_array_equal(s[:, :, :, 3], x[:, 64:128, 1:])
    assert (np.diff(s, axis=-1) <= 0).all()
    for start, end in [(64, 72), (96, 128)]:
        z = x[:, start:end].sum(1)
        w = y[:, start:end].sum(1)
        ratios = s[:, start - 64 : end - 64, 1].sum(1) / z[:, :1]
        print(
            start,
            "feasible by stage",
            ratios.mean(0).round(4),
            "instant",
            round((w[:, 2] / w[:, 0]).mean(), 4),
        )
    a = ratios[:, 3].mean()
    print("execution", a >= 0.75 and a >= (w[:, 2] / w[:, 0]).mean() - 0.05)

    mixed, records = load("mixed_delay")
    normal, _ = load("mixed_instant")
    np.testing.assert_array_equal(mixed[:, :64], normal[:, :64])
    np.testing.assert_array_equal(x[:, :, 0], mixed[:, :, 0])
    ms = np.array([a["suffix"] for a in records])
    np.testing.assert_array_equal(ms[:, :, :, 3], mixed[:, 64:128, 1:])

    def rate(data, start, end):
        sums = data[:, start:end].sum(1)
        return (sums[:, 2] / sums[:, 0]).mean()

    retained = []
    for l, r in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        values = [rate(data, l, r) for data in (x, mixed, y, normal)]
        print(l, "lag frozen/mixed, instant frozen/mixed", np.round(values, 4))
        retained.append(values[3] >= values[2] - 0.03)
    z = mixed[:, 96:128].sum(1)
    print("mixed late stages", (ms[:, 32:, 1].sum(1) / z[:, :1]).mean(0).round(4))
    print(
        "mixed gate",
        all(retained)
        and rate(mixed, 96, 128) >= max(0.75, a + 0.10, rate(normal, 96, 128) - 0.05),
    )

    delayed, _ = load("history_delay")
    immediate, _ = load("history_instant")
    shuffled, _ = load("unpaired_delay")
    null, _ = load("unpaired_instant")
    for lagged, fast in [(delayed, immediate), (shuffled, null)]:
        np.testing.assert_array_equal(lagged[:, :64], fast[:, :64])
        np.testing.assert_array_equal(x[:, :, 0], lagged[:, :, 0])
    keep = []
    for l, r in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        vals = [rate(d, l, r) for d in (delayed, shuffled, immediate, null)]
        print(
            l,
            "history lag, shuffle lag, history instant, shuffle instant",
            np.round(vals, 4),
        )
        keep.append(vals[2] >= rate(y, l, r) - 0.03)
    val = rate(delayed, 96, 128)
    print(
        "history gate",
        all(keep) and val >= max(0.75, a + 0.10, rate(immediate, 96, 128) - 0.05),
    )
    print("history contribution", val >= rate(shuffled, 96, 128) + 0.05)

    data = []
    for prefix in ("executed", "crossed"):
        for body in ("delay", "instant"):
            arr, records = load(prefix + "_" + body)
            assert all(rec["unpaired"] == (prefix == "crossed") for rec in records)
            np.testing.assert_array_equal(arr[:, :, 0], x[:, :, 0])
            choices = np.array(
                [np.array(rec["choices"])[:, 1] / rec["n"] for rec in records]
            )
            print(
                prefix,
                body,
                "mixed fraction A B A",
                choices.reshape(4, 3, 64).mean((0, 2)).round(4),
            )
            data.append(arr)
    for lagged, fast in (data[:2], data[2:]):
        np.testing.assert_array_equal(lagged[:, :64], fast[:, :64])
    keep = []
    for l, r in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:
        vals = [rate(d, l, r) for d in data]
        print(l, "executed delay instant / shuffled delay instant", np.round(vals, 4))
        keep.append(vals[1] >= rate(y, l, r) - 0.03)
    val = rate(data[0], 96, 128)
    print(
        "executed gate",
        all(keep) and val >= max(0.75, a + 0.10, rate(data[1], 96, 128) - 0.05),
    )
    print("executed contribution", val >= rate(data[2], 96, 128) + 0.05)


def conditioned_report(prefix="conditioned", control="zero"):
    frozen, _ = load("delay")
    reference, _ = load("instant")
    data = []
    for name in (prefix, control):
        for suffix in ("delay", "instant"):
            x, _ = load(name + "_" + suffix)
            np.testing.assert_array_equal(x[:, :, 0], frozen[:, :, 0])
            data.append(x)
        np.testing.assert_array_equal(data[-2][:, :64], data[-1][:, :64])
    keep = []
    for l, r in [(32, 64), (64, 72), (96, 128), (128, 136), (160, 192)]:

        def metric(x):
            z = x[:, l:r].sum(1)
            return z[:, 2] / z[:, 0]

        vals = [metric(d).mean() for d in data]
        keep.append(vals[1] >= metric(reference).mean() - 0.03)
        print(l, "delay instant / zero delay instant", np.round(vals, 4))
        if l == 96:
            print("late delay per seed and arm", metric(data[0]).round(4))
            passed = vals[0] >= max(0.75, metric(frozen).mean() + 0.10, vals[1] - 0.05)
            causal = vals[0] >= vals[2] + 0.05
    print("execution", passed, "retention", all(keep), "state", causal)


if __name__ == "__main__":
    conditioned_report()

    specific = []
    for suffix in ("delay", "instant"):
        original, _ = load("conditioned_" + suffix)
        swap, _ = load("swap_" + suffix)
        np.testing.assert_array_equal(original[:, :65], swap[:, :65])
        np.testing.assert_array_equal(original[:, :, 0], swap[:, :, 0])

        def late(data):
            counts = data[:, 96:128].sum(1)
            return counts[:, 2] / counts[:, 0]

        loss = late(original) - late(swap)
        print(
            suffix, "opposite state", late(swap).mean().round(4), "loss", loss.round(4)
        )
        specific.append(loss.mean() > 0.05)
    print("specificity", all(specific))

    conditioned_report("reflect", "reflectzero")
    for name in ("conditioned_delay", "reflect_delay", "reflectzero_delay"):
        x, records = load(name)
        stages = np.array([row["suffix"] for row in records])
        np.testing.assert_array_equal(stages[:, :, :, 3], x[:, 64:128, 1:])
        assert (np.diff(stages, axis=-1) <= 0).all()
        for l, r in [(64, 72), (96, 128)]:
            totals = x[:, l:r, 0].sum(1)
            counts = stages[:, l - 64 : r - 64, 1].sum(1)
            rates = counts / totals[:, None]
            print(name, l, "attainable by stage", rates.mean(0).round(4))

    conditioned_report("allsteps", "allzero")
    for name in ("allsteps_delay", "allzero_delay"):
        x, records = load(name)
        stages = np.array([row["suffix"] for row in records])
        np.testing.assert_array_equal(stages[:, :, :, 3], x[:, 64:128, 1:])
        for l, r in [(64, 72), (96, 128)]:
            rates = stages[:, l - 64 : r - 64, 1].sum(1) / x[:, l:r, 0].sum(1)[:, None]
            print(name, l, rates.mean(0).round(4))
