import json
import time
import sys
from pathlib import Path
import torch as t
import numpy as np
from .self_motion import (
    blind,
    remaining,
    Pool,
    grid,
    net,
    command,
    scene,
    Strip,
    Rotor,
    hit,
    LIVE,
)


from .late_trace import sense_motion


@t.no_grad()
def evaluate(seed, b, live=False, paired=False, pool=False, fresh=False, late=False):
    n = 4096
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    tag = (
        "late_motion"
        if late
        else "pooled_motion"
        if pool
        else "paired_motion"
        if paired
        else "self_motion"
    )
    d = 21 if paired else 19
    make = Pool if pool else net
    first, second = make(d), make(d + 2)
    for model, w in zip(
        [first, second],
        t.load(f"runs/{tag}_{seed}.pt", map_location="cpu", weights_only=True),
    ):
        model.load_state_dict(w)
    traced = "--trace" in sys.argv
    if traced:
        second = Pool(25)
        second.load_state_dict(
            t.load(f"runs/late_trace_{seed}.pt", map_location="cpu", weights_only=True)
        )
    t.manual_seed(
        (
            (470000 if fresh else 469000)
            if late
            else 467000
            if fresh
            else 466000
            if paired
            else 464000
        )
        + 2 * seed
        + b
    )
    h, g, s, prev = [
        v.cpu() for v in scene(eye.cuda(), grid()[b].expand(n, -1).cuda(), True)
    ]
    sign = s.numpy().ravel()
    prior = Rotor(b, n)
    prev[:, 1] = t.tensor(prior.advance(0.13 * prev[:, 0].numpy() * sign, 3) / 0.13)
    passive = (t.randint(2, (n, 1)) * 2 - 1).float()
    result = {}
    modes = [
        ("unknown", prev * 0),
        ("known", prev),
        ("command_only", prev * t.tensor([1.0, 0.0])),
        ("motion_only", prev * t.tensor([0.0, 1.0])),
    ]
    if paired:
        command2 = (t.randint(2, (n, 1)) * 2 - 1).float()
        z2 = Rotor(b, n).advance(0.13 * command2.numpy().ravel() * sign, 3) / 0.13
        full = t.cat([prev, command2, t.tensor(z2[:, None], dtype=t.float32)], 1)

        def evidence(prob, reverse):
            row = full.clone()
            row[:, 1::2] *= 1 - 2 * (t.rand(n, 1) < prob).float()
            if reverse:
                row[:, 3] *= -1
            return row

        agree = evidence(0.02, False)
        modes = [
            ("unknown", evidence(0.5, True)),
            ("known", agree),
            ("prior_flip", agree * t.tensor([1.0, 1.0, 1.0, -1.0])),
        ]
    if late:
        choices = t.cat([command(first(blind(t.cat([h, e], 1)))) for _, e in modes[:2]])
        shuffled = choices[t.randperm(len(choices))]
        assert t.equal(choices.sort(0).values, shuffled.sort(0).values)
    for index, (mode, evidence) in enumerate(modes):
        x = t.cat([h, evidence], 1)
        chosen = command(first(blind(x) if late else x))
        row = {"move": chosen.abs().mean().item()}
        arms = [("own", chosen), ("idle", chosen * 0), ("passive", passive)]
        if late and index < 2:
            arms.append(("matched", shuffled[index * n : (index + 1) * n]))
        for tag, u in arms:
            arm = Rotor(b, n)
            a = 0.13 * u.numpy().ravel() * sign
            z = sense_motion(arm, a, traced)
            fork = arm.state.copy()
            for label, mult in [("", 1), ("_masked", 0), ("_flip", -1)]:
                arm.state = fork.copy()
                v = command(second(t.cat([x, u, z * mult], 1)))
                c = (
                    (remaining(u.numpy().ravel()) if late else 0.26)
                    * v.numpy().ravel()
                    * sign
                )
                arm.advance(c, 11)
                ok = hit(g.numpy().ravel(), arm.state[:, 1])
                row[tag + label] = float(ok.mean())
                if mult == 1:
                    natural = v
                    if live and mode in ("unknown", "known") and tag == "own":
                        for j in range(2):
                            LIVE.write_text(
                                json.dumps(
                                    [
                                        [5, 7.5][b],
                                        float(g[j, 0]),
                                        [float(a[j]), float(c[j]), float(c[j])],
                                        0,
                                        [0, 0, 0],
                                    ]
                                )
                            )
                            time.sleep(1.5)
                elif mult == -1:
                    row[tag + "_changed"] = float((v != natural).float().mean())
        result[mode] = row
    u, k = result["unknown"], result["known"]
    result["passed"] = (
        u["own"] >= 0.65
        and k["own"] >= 0.90
        and u["move"] - k["move"] >= 0.20
        and u["own"] - u["idle"] >= 0.10
        and u["own"] - u["own_flip"] >= 0.10
        and k["own"] - k["own_flip"] <= 0.05
    )
    if pool:
        result["passed"] &= result["prior_flip"]["move"] - k["move"] >= 0.20
    if late:
        result["passed"] &= (
            u["own"] + k["own"] - u["matched"] - k["matched"]
        ) / 2 >= 0.08
    return result


if __name__ == "__main__":
    late = "--late" in sys.argv
    pool = late or "--pool" in sys.argv
    fresh = "--fresh" in sys.argv
    paired = "--paired" in sys.argv or pool
    if "--trace" in sys.argv:
        assert late and fresh
    path = Path(
        "results/trace_rest"
        if "--trace" in sys.argv
        else ("results/late_fresh" if fresh else "results/late_motion")
        if late
        else "results/pooled_fresh"
        if fresh
        else "results/pooled_motion"
        if pool
        else "results/paired_motion"
        if paired
        else "results/self_motion"
    )
    path.mkdir(exist_ok=True)
    for seed in (1, 2):
        for b in (0, 1):
            r = evaluate(seed, b, "--live" in sys.argv, paired, pool, fresh, late)
            (path / f"{seed}_{b}.json").write_text(json.dumps(r, indent=2))
            print(
                seed,
                b,
                r["passed"],
                [
                    [
                        round(r[m][k], 3)
                        for k in (
                            "move",
                            "own",
                            "idle",
                            "passive",
                            "own_masked",
                            "own_flip",
                        )
                    ]
                    for m in r
                    if m != "passed"
                ],
                flush=True,
            )
