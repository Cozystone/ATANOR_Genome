"""Zero-shot surface transfer with one physical trajectory per lane and life."""

from pathlib import Path
import sys, json
import torch as t
import numpy as np
from .surface_state import read, step
from .volatility import Controller, vision, signals
from .self_motion import grid, scene, remaining, command, Rotor, hit, LIVE


def surfaces(n, close):
    a, b = t.nn.functional.normalize(t.randn(2, n, 16), dim=-1)
    if close:
        b = 0.8 * a + 0.6 * t.nn.functional.normalize(b - (a * b).sum(1, True) * a)
    return t.stack([a, b], 1)


def score(rows):
    counts = np.array(rows).sum(0)
    s, w = counts[:, 1:] / counts[:, :1]
    total = counts.sum(0)
    gain = (total[1] - total[2:5].max()) / total[0]
    passed = bool(
        w[5] - s[5] >= 0.20 and gain >= 0.03 and s[0] >= 0.9 and w[0] - w[4] >= 0.1
    )
    return passed, [gain, s[0], w[0], s[5], w[5], w[0] - w[4]]


@t.no_grad()
def run(seed, b, mode, live):
    bank = (
        dict(
            screen=480000,
            swap=481000,
            close=482000,
            noisy=483000,
            identical=484000,
            orthogonal=486000,
            independent=487000,
            rewired=488000,
            factor0=491000,
            factor1=491000,
        )[mode]
        + 2 * seed
        + b
    )
    shifted = "--shifted" in sys.argv
    if shifted:
        assert mode == "orthogonal"
    m = Controller()
    m.load_state_dict(
        t.load(f"runs/volatility_{seed}.pt", map_location="cpu", weights_only=True)
    )
    eye = vision(seed)
    rng = np.random.default_rng(bank)
    t.manual_seed(bank)
    n = 256
    q = grid()[b].expand(n, -1).cuda()
    arm = Rotor(b, 4 * n)
    fork = Rotor(b, n)
    state = t.zeros(n * 3, 16, 16)
    plain = t.zeros(1, n, 16)
    skin = surfaces(n, mode == "close")
    role = rng.integers(2, size=n)
    fixed = rng.choice([-1.0, 1.0], (n, 2))
    mapped = mode in ("orthogonal", "independent", "rewired", "factor0", "factor1")
    noisy = mapped or mode in ("noisy", "identical")
    count = 4 if noisy else 2
    if noisy:
        skin = t.nn.functional.normalize(t.randn(n, 4, 16), dim=-1)
        if mode == "identical":
            skin = skin[:, :1].expand_as(skin)
        role = rng.random((n, 4)).argsort(1) < 2
        fixed = rng.choice([-1.0, 1.0], (n, 4))
    if mapped:
        from .surface_map import rotation, wiring, render, encode

        tag = "shifted_map" if shifted else "surface_map"
        if mode.startswith("factor"):
            from .surface_map import paired_render

            decoy = rotation(t.randn(n, 4, 4))
            tag = mode
        w = t.load(f"runs/{tag}_{seed}.pt", weights_only=True)
        mix = wiring(mode == "rewired")
        core = t.randn(n, 4, 4)
        skin = (
            t.nn.functional.normalize(core, dim=-1)
            if mode == "independent"
            else rotation(core)
        )
        raw_state = t.zeros(n, 16, 16)
    rows = []
    for i in range(192):
        if i:
            arm.advance(np.zeros(4 * n), 14)
        if i == 96 and mode == "swap":
            role = 1 - role
        item = rng.integers(count, size=n)
        volatile = role[np.arange(n), item] if noisy else item == role
        sign = np.tile(
            np.where(volatile, rng.choice([-1.0, 1.0], n), fixed[np.arange(n), item]), 4
        )
        e = skin[np.arange(n), item]
        other = skin[np.arange(n), rng.integers(count, size=n)]
        if mode.startswith("factor"):
            noise = t.randn(n, 8)
            pattern = decoy[np.arange(n), rng.integers(4, size=n)]
            raw = paired_render(e, pattern, noise, mix)
            e = encode(w, raw)
            other = encode(w, paired_render(other, pattern, noise, mix))
        elif mapped:
            nuisance = t.randn(n, 12)
            raw = render(e, nuisance, mix)
            e = encode(w, raw)
            other = encode(w, render(other, nuisance, mix))
        elif noisy:
            gain = t.rand(n, 1) + 0.5
            noise = t.randn_like(e) * 0.1
            e = t.nn.functional.normalize(e * gain + noise)
            other = t.nn.functional.normalize(other * gain + noise)
        cue = t.cat([e, other, e])
        own, scrambled, forced = read(state, cue).chunk(3)
        h = t.cat(
            [own, read(raw_state, raw) if mapped else plain[0], scrambled, forced]
        )
        u = command(m.first(h))
        u[3 * n :] = u[:n][rng.permutation(n)]
        assert t.equal(u[:n].sort(0).values, u[3 * n :].sort(0).values)
        start = arm.state.copy()
        a = 0.13 * u.numpy().ravel() * sign
        trace = []
        arm.advance(a, 3, trace)
        early = t.tensor(trace[0], dtype=t.float32)
        image, g, _, _ = scene(eye, q, True)
        target = start[:, 1] + np.tile(g.cpu().numpy().ravel(), 4)
        x = t.cat([h, image.cpu().repeat(4, 1), u, early / 0.13], 1)
        v = command(m.final(x))
        masked = x[:n].clone()
        masked[:, -3:] = 0
        fork.state = arm.state[:n].copy()
        fork.advance(
            (remaining(u[:n]) * command(m.final(masked))).numpy().ravel() * sign[:n], 11
        )
        blind_hit = hit(target[:n], fork.state[:, 1])
        c = remaining(u) * v
        applied = c.numpy().ravel() * sign
        response = t.tensor(arm.advance(applied, 3), dtype=t.float32)[:, None]
        arm.advance(applied, 8)
        one, two, three, four = signals(u, early, c, response).chunk(4)
        state = step(m.cell, state, cue, t.cat([one, three, four]))
        if mapped:
            raw_state = step(m.cell, raw_state, raw, two)
        else:
            _, plain = m.cell(two[:, None], plain)
        fields = [
            *hit(target, arm.state[:, 1]).reshape(4, n),
            blind_hit,
            *((u[:, 0] != 0).numpy().reshape(4, n)),
        ]
        rows.append(
            [
                [int(mask.sum()), *[int(f[mask].sum()) for f in fields]]
                for mask in (~volatile, volatile)
            ]
        )
        if live:
            LIVE.write_text(
                json.dumps(
                    [
                        [5, 7.5][b],
                        target[0],
                        [a[0], applied[0], applied[0]],
                        0,
                        start[0].tolist(),
                    ]
                )
            )
    assert np.allclose(arm.state[:, 0], 268.1)
    passed, metrics = score(rows)
    print(mode, seed, b, passed, np.round(metrics, 4), flush=True)
    return dict(bank=bank, passed=passed, rows=rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    folder = (
        Path(
            "results/surface_map"
            if mode in ("orthogonal", "independent", "rewired", "factor0", "factor1")
            else "results/surface_state"
        )
        / mode
    )
    if "--shifted" in sys.argv:
        folder = Path("results/surface_map/shifted")
    folder.mkdir(exist_ok=True, parents=True)
    for seed in [1, 2]:
        for b in [0, 1]:
            (folder / f"{seed}_{b}.json").write_text(
                json.dumps(run(seed, b, mode, "--live" in sys.argv))
            )
