"""Training-only parallel physical outcome forks and amortized future prediction."""

import sys, json
from pathlib import Path
import torch as t
from torch import nn
from .contact_horizon import (
    DRAIN,
    Horizon,
    paths,
    CENTRES,
    sample,
    whole,
    life,
    pool,
    REGIMES,
)


class Temporal(Horizon):
    def __init__(self, seed):
        super().__init__(seed)
        self.register_buffer("freq", t.randn(8) * 32)
        self.head[-1] = nn.Linear(64, 18)
        self.project = nn.Sequential(
            nn.Linear(8 + 16 + 2, 32), nn.SiLU(), nn.Linear(32, 6)
        )

    def encode(self, d):
        phase = d.unsqueeze(-1) * self.freq
        return t.cat([phase.cos(), phase.sin()], -1)

    def trace(self, z, a, s, d, light):
        return self.project(t.cat([z, self.encode(d), t.stack([s, light], -1)], -1))

    def predict(self, h, z, s):
        y = self.head(t.cat([h, z, s[..., None]], -1))[..., :2]
        return y if self.near else y.flip(-1)

    def innovation(self, changes):
        return t.tensor(sum(changes) - len(changes) * changes[0])


class InteractionHead(nn.Sequential):
    def forward(self, inputs):
        w = self[0].weight
        left = (
            nn.functional.linear(inputs[..., :16], w[:, :16])
            + inputs[..., 24:] * w[:, 24]
        )
        right = nn.functional.linear(inputs[..., 16:24], w[:, 16:24])
        x = self[1](left + right + self[0].bias + left * right)
        return self[4](self[3](self[2](x)))


class Interaction(Temporal):
    def __init__(self, seed):
        super().__init__(seed)
        self.head = InteractionHead(*self.head)


class JointHead(nn.Sequential):
    def forward(self, inputs):
        x = self[1](self[0](inputs))
        summary = x.amax(-2, keepdim=True)
        x = x + summary @ self.link
        return self[4](self[3](self[2](x)))


class Joint(Temporal):
    def __init__(self, seed):
        super().__init__(seed)
        self.head = JointHead(*self.head)
        self.head.link = nn.Parameter(t.zeros(64, 64))


class Contrast(Temporal):
    def predict(self, h, z, s):
        near, change = self.head(t.cat([h, z, s[..., None]], -1))[..., :2].unbind(-1)
        return t.stack((near if self.near else near + change, near), -1)


class Motor(Temporal):
    def __init__(self, seed):
        super().__init__(seed)
        self.offset = nn.Parameter(t.zeros(33, 8))

    def sense(self, x, a):
        return super().sense(x, a) + self.offset[a]


class Context(Temporal):
    def trace(self, z, a, s, d, light):
        return super().trace(z, a, t.zeros_like(s), d, light)


class SelfForecast(Temporal):
    def __init__(self, seed):
        super().__init__(seed)
        self.feedback = nn.Parameter(t.zeros(16, 32))

    def observe(self, h, z, s, d, light):
        first = self.project[0](t.cat([z, self.encode(d), t.stack([s, light], -1)], -1))
        with t.no_grad():
            predicted = self.head(t.cat([h, z, s[..., None]], -1))[..., 2:]
        return self.project[1:](first + predicted @ self.feedback)


def curve_loss(logits, changed):
    length = changed.size(1)
    start, end = t.triu_indices(length, length, 1, device=changed.device)
    return nn.functional.binary_cross_entropy_with_logits(
        logits[:, start, end - start - 1], changed[:, start, end].float()
    )


def train(
    seed,
    temporal=False,
    experienced=False,
    physical=False,
    self_feedback=False,
    realized=False,
    retained=False,
    refine=False,
    sequential=False,
    extended=False,
    continuous=False,
    context=False,
    motor=False,
    contrast=False,
    mismatch=False,
    persistent=False,
    interval=False,
    joint=False,
    interaction=False,
    prospective=False,
    coverage=False,
    persistence=False,
):
    t.manual_seed(524000 + seed)
    m = (
        Interaction(seed)
        if interaction
        else Joint(seed)
        if joint
        else Contrast(seed)
        if contrast
        else Motor(seed)
        if motor
        else Context(seed)
        if context
        else SelfForecast(seed)
        if self_feedback
        else Temporal(seed)
        if temporal
        else Horizon(seed)
    ).cuda()
    val = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    extra = []
    if mismatch or prospective:
        with t.random.fork_rng():
            error = nn.Linear(64, 16).cuda()
        extra = list(error.parameters())
    if persistence:
        with t.random.fork_rng():
            curve = nn.Linear(16, 31).cuda()
        extra = list(curve.parameters())
    opt = t.optim.Adam([*m.parameters(), *val.parameters(), *extra])
    p = paths().cuda()
    c = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    n, l = 32, 32
    sampler = None
    if experienced:
        import copy

        ref = copy.deepcopy(m)
        ref.load_state_dict(t.load(f"runs/temporal_body_{seed}.pt", weights_only=True))

        @t.no_grad()
        def sampler(x, s):
            zs = (
                (x @ ref.focus.flatten(0, 1).T)
                .reshape(n, l, 2, 33, 4)
                .transpose(2, 3)
                .flatten(3)
            )
            return ref.predict(
                s.new_zeros(n, l, 33, 16), zs, s[..., None].expand(-1, -1, 33)
            )[..., 0].argmax(2)

    if sequential:
        from .sequential_evidence import Evidence

        actor = Evidence(m, continuous)
    else:
        actor = None
    if persistent:
        from .persistent_scenes import Scenes

        actor = Scenes(m)
    for i in range(8000 if extended else 4000):
        if refine:
            with t.no_grad():
                rng = t.cuda.get_rng_state()
                x0, a0, s0, _, light0, _, _, d0 = sample(p, c, n, l, True, True)
                z0 = m.sense(x0, a0)
                states0, _ = m.cell(
                    m.trace(z0, a0, s0, d0.gather(2, a0[..., None]).squeeze(2), light0)
                )
                past = nn.functional.pad(states0[:, :-1], (0, 0, 1, 0))
                choices = (
                    (x0 @ m.focus.flatten(0, 1).T)
                    .reshape(n, l, 2, 33, 4)
                    .transpose(2, 3)
                    .flatten(3)
                )
                picked = m.predict(
                    past[:, :, None].expand(-1, -1, 33, -1),
                    choices,
                    s0[..., None].expand(-1, -1, 33),
                )[..., 0].argmax(-1)
                t.cuda.set_rng_state(rng)

                def sampler(x, s):
                    return picked

        x, a, s, end, light, outs, lights, *signals = sample(
            p, c, n, l, True, temporal, sampler, physical, retained, actor, persistence
        )
        d = signals[0] if temporal else outs - s[..., None]
        if i == 0:
            t.testing.assert_close(outs.gather(2, a[..., None]).squeeze(2), end)
            t.testing.assert_close(lights.gather(2, a[..., None]).squeeze(2), light)
        z = m.sense(x, a)
        actual = d.gather(2, a[..., None]).squeeze(2)
        if self_feedback:
            prev = s.new_zeros(1, n, 16)
            seq = []
            for j in range(l):
                inp = m.observe(prev[0], z[:, j], s[:, j], actual[:, j], light[:, j])
                _, prev = m.cell(inp[:, None], prev)
                seq.append(prev[0])
            states = t.stack(seq, 1)
        else:
            states, _ = m.cell(m.trace(z, a, s, actual, light))
        h = nn.functional.pad(states[:, :-1], (0, 0, 1, 0))
        zs = (
            (x @ m.focus.flatten(0, 1).T)
            .reshape(n, l, 2, 33, 4)
            .transpose(2, 3)
            .flatten(3)
        )
        if motor:
            zs = zs + m.offset
        hx = h.unsqueeze(2).expand(-1, -1, 33, -1)
        st = s[..., None].expand_as(outs)
        y = m.head(t.cat([hx, zs, st[..., None]], -1))
        v = val(t.cat([h, s[..., None]], -1)).squeeze(-1)
        with t.no_grad():
            tr = m.trace(zs, t.arange(33, device="cuda").expand_as(outs), st, d, lights)
            if self_feedback:
                tr = m.observe(hx, zs, st, d, lights)
            _, after = m.cell(tr.reshape(-1, 1, 6), hx.reshape(1, -1, 16).contiguous())
            delta = whole(outs) - whole(st)
            future = val(
                t.cat([after.view(n, l, 33, 16), outs[..., None]], -1)
            ).squeeze(-1)
            if contrast:
                baseline = val(t.cat([hx, outs[..., None]], -1)).squeeze(-1)
                future = (future - baseline) * (outs > 0) - delta
            if interval:
                future = future / 2
            target = y[..., 0].detach().amax(2)
            if realized:
                # Query the next independent layout at the actual ending store.
                store = end[:, :-1, None].expand(-1, -1, 33)
                choice, gains = zs[:, 1:], d[:, 1:]
                if retained:
                    scene, gains = signals[1:]
                    choice = (
                        (scene @ m.focus.flatten(0, 1).T)
                        .reshape(n, l - 1, 2, 33, 4)
                        .transpose(2, 3)
                        .flatten(3)
                    )
                selected = m.predict(hx[:, 1:], choice, store)[..., 1].argmax(
                    -1, keepdim=True
                )
                realized_gain = gains.gather(2, selected).squeeze(-1)
                prior = end[:, :-1]
                target = whole(
                    (prior - 32 * DRAIN + realized_gain).clamp(0, 1)
                ) - whole(prior)
        if realized:
            v = val(t.cat([states[:, :-1], prior[..., None]], -1)).squeeze(-1)
        loss = (
            (y[..., 0] - delta).square().mean()
            + (y[..., 1] - delta - future).square().mean()
            + (v - target).square().mean()
        )
        if temporal:
            loss = loss + (y[..., 2:] - m.encode(d)).square().mean()
        if continuous:
            active = (s > 0).float()
            per_step = (
                (y[..., 0] - delta).square()
                + (y[..., 1] - delta - future * (outs > 0)).square()
            ).mean(-1)
            per_step = (
                per_step
                + (v - target).square()
                + (y[..., 2:] - m.encode(d)).square().mean((-1, -2))
            )
            loss = (active * per_step).sum() / active.sum()
        if mismatch:
            shared = m.head[:-1](t.cat([hx, zs, st[..., None]], -1))
            target_error = (y[..., 2:].detach() - m.encode(d)).square()
            loss = loss + (error(shared) - target_error).square().mean()
        if coverage:
            with t.no_grad():
                # Counterbalance commands across examples, independent of outcomes.
                ix = (t.arange(n * l, device=s.device).reshape(n, l, 1) + i) % 33
                branch = after.reshape(n, l, 33, 16).gather(
                    2, ix[..., None].expand(-1, -1, 1, 16)
                )
                reserve = outs.gather(2, ix)
                forecast = m.head(
                    t.cat(
                        [
                            branch.expand(-1, -1, 33, -1),
                            zs.roll(1, 0),
                            reserve[..., None].expand(-1, -1, 33, -1),
                        ],
                        -1,
                    )
                )
                desired = forecast[..., 0].amax(2)
            fitted = val(t.cat([branch.squeeze(2), reserve], -1)).squeeze(-1)
            loss = (
                loss
                - (v - target).square().mean() / 2
                + (fitted - desired).square().mean() / 2
            )
        if prospective:
            # Rotating offset spans the complete history with no new randomness.
            lag = 1 + i % (l - 1)
            future_input = t.cat([hx[:, :-lag], zs[:, lag:], st[:, lag:, :, None]], -1)
            forecast = error(m.head[:-1](future_input))
            loss = loss + (forecast - m.encode(d[:, lag:])).square().mean()
        if persistence:
            loss = loss + curve_loss(curve(h), signals[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(seed, i, loss.item(), flush=True)
    name = "temporal_body" if temporal else "parallel_bodily"
    if experienced:
        name = "experienced_body"
    if physical:
        name = "physical_body"
    if self_feedback:
        name = "self_forecast"
    if realized:
        name = "realized"
    if retained:
        name = "retained"
    if refine:
        name = "refined"
    if sequential:
        name = "sequential_long" if extended else "sequential"
    if continuous:
        name = "continuous"
    if context:
        name = "context"
    if motor:
        name = "motor"
    if contrast:
        name = "contrast"
    if mismatch:
        name = "mismatch"
    if persistent:
        name = "persistent"
    if interval:
        name = "interval"
    if joint:
        name = "joint"
    if interaction:
        name = "interaction"
    if prospective:
        name = "prospective"
    if coverage:
        name = "coverage"
    if persistence:
        name = "persistence"
        t.save(curve.cpu().state_dict(), f"runs/curve_{seed}.pt")
    t.save(m.cpu().state_dict(), f"runs/{name}_{seed}.pt")


def evaluate(seed, live, temporal=False):
    name = "temporal_body" if temporal else "parallel_bodily"
    m = Temporal(seed) if temporal else Horizon(seed)
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    root = Path("results", name)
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
        train(seed, "--temporal" in sys.argv)
    evaluate(seed, "--live" in sys.argv, "--temporal" in sys.argv)
