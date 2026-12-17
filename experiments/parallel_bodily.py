"""Training-only parallel physical outcome forks and amortized future prediction."""

import sys, json
from pathlib import Path
import torch as t
from torch import nn
from .contact_horizon import Horizon, paths, CENTRES, sample, whole, life, pool, REGIMES


def train(seed):
    t.manual_seed(524000 + seed)
    m = Horizon(seed).cuda()
    val = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    opt = t.optim.Adam([*m.parameters(), *val.parameters()])
    p = paths().cuda()
    c = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    n, l = 32, 32
    for i in range(4000):
        x, a, s, end, light, outs, lights = sample(p, c, n, l, True)
        if i == 0:
            t.testing.assert_close(outs.gather(2, a[..., None]).squeeze(2), end)
            t.testing.assert_close(lights.gather(2, a[..., None]).squeeze(2), light)
        z = m.sense(x, a)
        states, _ = m.cell(m.trace(z, a, s, end - s, light))
        h = nn.functional.pad(states[:, :-1], (0, 0, 1, 0))
        zs = (
            (x @ m.focus.flatten(0, 1).T)
            .reshape(n, l, 2, 33, 4)
            .transpose(2, 3)
            .flatten(3)
        )
        hx = h.unsqueeze(2).expand(-1, -1, 33, -1)
        st = s[..., None].expand_as(outs)
        y = m.head(t.cat([hx, zs, st[..., None]], -1))
        v = val(t.cat([h, s[..., None]], -1)).squeeze(-1)
        with t.no_grad():
            tr = m.trace(
                zs, t.arange(33, device="cuda").expand_as(outs), st, outs - st, lights
            )
            _, after = m.cell(tr.reshape(-1, 1, 6), hx.reshape(1, -1, 16).contiguous())
            delta = whole(outs) - whole(st)
            future = val(
                t.cat([after.view(n, l, 33, 16), outs[..., None]], -1)
            ).squeeze(-1)
        loss = (
            (y[..., 0] - delta).square().mean()
            + (y[..., 1] - delta - future).square().mean()
            + (v - y[..., 0].detach().amax(2)).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(m.cpu().state_dict(), f"runs/parallel_bodily_{seed}.pt")


def evaluate(seed, live):
    m = Horizon(seed)
    m.load_state_dict(t.load(f"runs/parallel_bodily_{seed}.pt", weights_only=True))
    root = Path("results/parallel_bodily")
    root.mkdir(exist_ok=True)
    results = {}
    for mode in ("two", "near", "clear"):
        m.near = mode == "near"
        results[mode] = {}
        for r in REGIMES:
            row = pool(
                [
                    life(
                        m,
                        720000 + i,
                        r,
                        clear=mode == "clear",
                        live=live and mode == "two" and i == 0 and r == "volatile",
                    )
                    for i in range(32)
                ]
            )
            results[mode][r] = row
            print(
                seed,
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
    seed = int(sys.argv[1])
    if "--eval" not in sys.argv:
        train(seed)
    evaluate(seed, "--live" in sys.argv)
