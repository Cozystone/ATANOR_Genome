import sys, json
from pathlib import Path
import torch as t
from .parallel_bodily import (
    Interaction,
    Joint,
    Contrast,
    Motor,
    Context,
    SelfForecast,
    Temporal,
    life,
    pool,
    REGIMES,
)


def run(
    seed,
    variable,
    live,
    experienced=False,
    comparison=None,
    feedback=False,
    arm=None,
    bank=None,
):
    m = (
        Interaction(seed) if arm=="interaction" else Joint(seed)
        if arm == "joint"
        else Contrast(seed)
        if arm == "contrast"
        else Motor(seed)
        if arm == "motor"
        else Context(seed)
        if arm == "context"
        else SelfForecast(seed)
        if feedback
        else Temporal(seed)
    )
    name = "experienced_body" if experienced else "temporal_body"
    if comparison:
        name = comparison
    if feedback:
        name = "self_forecast"
    if arm:
        name = arm
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    root = Path("results", "temporal_coast" if variable else "temporal_audit")
    if experienced:
        root = Path("results/experienced_coast")
    if comparison:
        root = Path("results", name + "_transfer")
    if feedback:
        root = Path("results/self_forecast_coast")
    if arm:
        root = Path("results", name + "_" + str(bank or 720400))
    root.mkdir(exist_ok=True)
    results = {}
    for mode in ("two", "mask", "near", "clear"):
        m.near = mode == "near"
        results[mode] = {}
        for r in REGIMES if mode == "two" else ("volatile",):
            row = pool(
                [
                    life(
                        m,
                        (bank or (720600 if comparison else 720400)) + i,
                        r,
                        clear=mode == "clear",
                        mask=mode == "mask",
                        variable=variable,
                        live=live and mode == "two" and i == 0 and r == "volatile",
                    )
                    for i in range(64)
                ]
            )
            results[mode][r] = row
            print(
                seed,
                variable,
                mode,
                r,
                [
                    row[k]
                    for k in (
                        "died",
                        "good",
                        "bad",
                        "checks",
                        "after_check_good",
                        "after_check",
                    )
                ],
                flush=True,
            )
        (root / f"{seed}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        "--coast" in sys.argv,
        "--live" in sys.argv,
        feedback="--feedback" in sys.argv,
    )
