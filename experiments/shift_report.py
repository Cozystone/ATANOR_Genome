"""Audit retention at each sensory distribution boundary."""

from pathlib import Path
import json
import numpy as np
from .sequential_mix_report import load


def losses():
    for seed in (1, 2):
        data = np.array(
            json.loads(Path(f"results/shifts/loss_{seed}.json").read_text())
        )
        assert data.shape == (4, 4) and np.isfinite(data).all() and (data > 0).all()
        worst = max(data[i, j] / data[0, j] for i in range(1, 4) for j in range(i))
        print(
            "seed",
            seed,
            "max ratio vs entry",
            round(worst, 4),
            "vs post-training",
            round(
                max(data[i, j] / data[j, j] for i in range(1, 4) for j in range(i)), 4
            ),
        )
        yield worst <= 1.1


def panel(
    task,
    body,
    order_test=False,
    consolidate=False,
    horizon=False,
    motor=False,
    prefix=False,
):
    if prefix:
        assert not motor
        motor = True
    if motor:
        assert not horizon
        horizon = True
    folder = "orders" if order_test else "shifts"
    if consolidate or horizon:
        assert order_test and not (consolidate and horizon)
        folder = (
            (
                "retained"
                if prefix == "retained"
                else "prefix"
                if prefix
                else "motor_consistency"
            )
            if motor
            else "three_motion"
            if horizon
            else "consolidation"
        )
        equal = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/orders/{task}/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
    base, _ = load(f"sequential_mix/{task}/varied", body)
    rows = [
        json.loads(s)
        for s in Path(f"results/{folder}/{task}/{body}.jsonl").read_text().splitlines()
    ]
    assert [(r["seed"], r["body"]) for r in rows] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(
        r["bank"] == 40000
        and r.get("plant", "rigid") == body
        and abs(r["time"] - 134.4) < 1e-6
        for r in rows
    )
    x = np.array([r["mixed_reaches"] for r in rows])
    a = np.array([r["mixture"] for r in rows])
    assert a.shape == (4, 576, 4) and x.shape == base.shape
    assert (a[:, 0] == 0).all() and (abs(a) <= 1.000001).all()
    assert (x[..., 1:7] <= x[..., 7:]).all() and (x[..., 7:] <= x[..., :1]).all()
    if prefix == "retained":
        cumulative = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/prefix/{task}/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        assert cumulative.shape == x.shape
        cols = [0, 1, 2, 5, 6, 7, 8, 11, 12]
        np.testing.assert_array_equal(x[..., cols], cumulative[..., cols])
    if order_test:
        previous = np.array(
            [
                json.loads(line)["mixed_reaches"]
                for line in Path(f"results/shifts/{task}/{body}.jsonl")
                .read_text()
                .splitlines()
            ]
        )
        np.testing.assert_array_equal(
            x[..., [0, 1, 5, 6, 7, 11, 12]], previous[..., [0, 4, 5, 6, 10, 11, 12]]
        )
    else:
        np.testing.assert_array_equal(
            x[..., [0, 1, 5, 6, 7, 11, 12]], base[..., [0, 2, 1, 6, 8, 7, 12]]
        )
    if consolidate or horizon:
        cols = [0, 1, 2, 5, 6, 7, 8, 11, 12]
        np.testing.assert_array_equal(x[..., cols], equal[..., cols])
    for l in (96, 160):
        y = x[:, l : l + 32].sum(1)
        rates = y[:, :, 1:7] / y[:, :, :1]
        h, v, _ = rates.mean(0)
        if prefix == "retained":
            prior = cumulative[:, l : l + 32, 0].sum(1)
            prior_floor = (prior[:, 3:5] / prior[:, :1]).mean(0).min()
            print("vs cumulative", round(min(h[2:4]) - prior_floor, 5))
            stats = np.array([r["travel_stats"] for r in rows])
            assert stats.shape == (4, 576, 4, 3) and np.isfinite(stats).all()
            energy, cross, err = stats[:, l * 3 : (l + 32) * 3].sum((0, 1)).T
            assert (energy > 0).all()
            print(
                "gain",
                (cross / energy).round(3),
                "nrmse",
                np.sqrt(err / energy).round(3),
            )
        cs = a[:, l * 3 : (l + 32) * 3].mean((0, 1))
        if order_test:
            ref = previous[:, l : l + 32, 0].sum(1)
            past = (ref[:, 1:5] / ref[:, :1]).mean(0)
            raw, avg = abs(h[0] - h[1]), abs(h[2] - h[3])
            floor = min(h[2:4])
            keep = (
                avg <= 0.03 and floor >= max(past) - 0.03 and min(v[2:4]) >= v[5] - 0.03
            )
            progress = floor >= past[0] + 0.03
            full = min(cs[2:]) >= 0.90 and floor >= h[4] - 0.05
            print(
                task,
                body,
                l,
                h[:4].round(4),
                "gap",
                np.round([raw, avg], 4),
                "loss",
                round(max(past) - floor, 4),
                keep,
                progress,
                full,
            )
            if horizon:
                gain = floor - min(h[:2])
                print(
                    "vs one",
                    round(gain, 5),
                    "cos",
                    cs[2:].round(3),
                    "visible loss",
                    round(v[5] - min(v[2:4]), 4),
                )
                yield gain >= (0.03 if task == "joint" else -0.03), keep, progress, full
            elif consolidate:
                y0 = equal[:, l : l + 32, 0].sum(1)
                gain = floor - (y0[:, 3:5] / y0[:, :1]).mean(0).min()
                print("vs equal", round(gain, 5))
                yield gain >= 0.01, keep, progress, full
            else:
                yield raw >= 0.03, keep, progress, full
            continue
        keep = (h[1:4] >= h[0] - 0.03) & (v[1:4] >= v[5] - 0.03)
        progress = h[3] >= h[0] + 0.03
        full = cs[3] >= 0.9 and h[3] >= h[4] - 0.05
        print(
            task,
            body,
            l,
            h[:5].round(4),
            "visible worst",
            round(v[5] - min(v[1:4]), 4),
            "cos",
            cs.round(3),
            keep,
            progress,
            full,
        )
        yield keep.all(), progress, full


if __name__ == "__main__":
    import sys

    order_test = "--order-test" in sys.argv
    consolidate = "--consolidate" in sys.argv
    prefix = "retained" if "--retained" in sys.argv else "--prefix" in sys.argv
    motor = "--motor-consistency" in sys.argv
    horizon = "--three" in sys.argv
    if not order_test:
        print("prediction", all(list(losses())))
    for task, bodies in (
        ("joint", ("spring", "slide")),
        ("old", ("spring", "slide", "rigid")),
    ):
        scores = np.array(
            [
                s
                for b in bodies
                for s in panel(task, b, order_test, consolidate, horizon, motor, prefix)
            ]
        )
        print(
            task,
            (
                (
                    "vs one"
                    if horizon or motor or prefix
                    else "advantage"
                    if consolidate
                    else "sensitive"
                )
                + ", retained, improved, calibrated"
                if order_test
                else "retained, improved, calibrated"
            ),
            scores.sum(0),
            "of",
            len(scores),
        )
