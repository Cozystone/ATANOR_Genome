"""Paired terminal heads. Each training scene yields just one terminal event."""

import sys
from .response import Response
import numpy as np
import torch as t
from torch import nn
from .picture_touch import Touch, frames, grid, P, F


class Terminal(Touch):
    def __init__(self, seed, mode, prefix=""):
        super().__init__()
        self.load_state_dict(
            t.load(f"runs/{prefix}touch_motor_{seed}.pt", weights_only=True)
        )
        self.requires_grad_(False)
        self.mode = mode
        self.heads[2].requires_grad_(True)
        self.motion = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 1))
        self.contact = nn.Sequential(
            nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def scores(self, h, j, history):
        if j == 2 and self.mode == "factor":
            return self.contact(t.cat([h, self.motion(history)], -1)).squeeze(-1)
        return super().scores(h, j, history)


class Conditioned(Terminal):
    def enable(self, all_steps=False, ticks=False, within=False):
        self.cell = nn.GRUCell(17 if ticks else 6, 16)
        self.modulation = nn.Linear(16, 128)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.context = None
        self.all_steps = all_steps
        if all_steps:
            self.initial = nn.Linear(16, 64)
            nn.init.zeros_(self.initial.weight)
            nn.init.zeros_(self.initial.bias)
        self.within = within
        if within:
            self.sensors = nn.ModuleList(nn.Linear(d, 64, bias=False) for d in (3, 6))
            for sensor in self.sensors:
                nn.init.zeros_(sensor.weight)
            self.samples = {}

    def sense(self, deltas, pool):
        assert self.within and deltas.size(1) in (3, 6)
        j = deltas.size(1) // 3
        if pool:
            pulses = deltas.reshape(len(deltas), j, 3)
            deltas = (
                pulses.mean(2, keepdim=True).expand_as(pulses).reshape(len(deltas), -1)
            )
        self.samples[j] = deltas

    def observe(self, history):
        self.context = self.cell(
            history, None if self.context is None else self.context.detach()
        )

    def scores(self, h, j, history):
        if (j == 0 and not self.all_steps) or (
            self.context is None and not self.within
        ):
            return super().scores(h, j, history)
        head = self.heads[j]
        pre = head[0](t.cat([h, history], -1))
        if self.within and j:
            extra = self.sensors[j - 1](self.samples[j][: len(h)])
            pre = pre + (extra[:, None] if h.ndim == 3 else extra)
        gain = 0
        if self.context is not None:
            state = self.context[: len(h)]
            gain = (
                self.initial(state)
                if j == 0
                else self.modulation(state).chunk(2, 1)[j - 1]
            )
            if h.ndim == 3:
                gain = gain[:, None]
        return head[1:](pre * (1 + gain)).squeeze(-1)


def carry_basis():
    from .reach_world import world, mj, rollout

    for delayed in (False, True):
        commands = np.repeat(np.eye(5)[:, :3], [3, 3, 8], axis=1)
        if delayed:
            commands = np.pad(commands[:, :-1], ((0, 0), (1, 0)))
            commands[3, 0] = 1
        initial = np.zeros((5, 3))
        initial[4, 2] = 1
        for b in (0, 1):
            m = world(b)
            states, _ = rollout.rollout(m, mj.MjData(m), initial, commands[..., None])
            yield states[:, :, 1:]


def delayed_grid():
    from .reach_world import world, mj, rollout

    commands = np.repeat(np.eye(3), [3, 3, 7], axis=1)
    commands = np.pad(commands, ((0, 0), (1, 0)))
    for b in (0, 1):
        m = world(b)
        states, _ = rollout.rollout(
            m, mj.MjData(m), np.zeros((3, 3)), commands[..., None]
        )
        yield states[:, :, 1]


def reflect_commands(events, rng):
    sign = 2 * t.randint(2, (len(events), 1), device=events.device, generator=rng) - 1
    out = events.clone()
    out[:, ::2] *= sign
    return out


def retained_loss(logits, event, prior, uniform=False):
    p = prior.detach().sigmoid()
    likelihood = t.where(event.bool(), p, 1 - p)
    if uniform:
        likelihood = likelihood.mean()
    bce = nn.functional.binary_cross_entropy_with_logits
    return bce(logits, event) + (likelihood * bce(logits, p, reduction="none")).mean()


def proprio(commands, deltas, pooled):
    if pooled:
        deltas = t.cat(
            [
                x.mean(1, keepdim=True).expand_as(x)
                for x in deltas.split((3, 3, 8), dim=1)
            ],
            1,
        )
    return t.cat((commands, deltas), 1)


def train(seed):
    t.manual_seed(430500 + seed)
    prefix = "causal_" if "--causal" in sys.argv else ""
    conditioned = "--conditioned" in sys.argv
    model = (Conditioned if conditioned else Terminal)(seed, "direct", prefix).cuda()
    extend = "--extend" in sys.argv
    if extend:
        model.load_state_dict(
            t.load(f"runs/{prefix}terminal_{seed}.pt", weights_only=True)
        )
        model.heads[1].requires_grad_(True)
        t.manual_seed(432500 + seed)
    curved = "--curved" in sys.argv
    if curved:
        assert extend and prefix
        model.load_state_dict(
            t.load(f"runs/causal_extend_{seed}.pt", weights_only=True)
        )
        t.manual_seed(830050 + seed)
    sequential = "--continue-motor" in sys.argv
    protected = "--protect" in sys.argv
    if sequential:
        assert curved and not any(x in sys.argv for x in ("--reflect", "--all-steps"))
        model.load_state_dict(t.load(f"runs/curved_{seed}.pt", weights_only=True))
        t.manual_seed(938000 + seed)
    retain = "--retain" in sys.argv
    uniform = "--uniform" in sys.argv
    if retain:
        from copy import deepcopy

        assert sequential and conditioned and not protected
        prior = deepcopy(model.heads[1:]).requires_grad_(False)
    within = "--within" in sys.argv
    ticks = "--ticks" in sys.argv
    if within:
        assert sequential and conditioned and not (retain or protected or ticks)
    if ticks:
        assert sequential and conditioned and not retain and not protected
    if protected:
        assert sequential and conditioned
        model.requires_grad_(False)
    if conditioned:
        assert "--mixed" in sys.argv and curved
        with t.random.fork_rng(devices=[]):
            model.enable("--all-steps" in sys.argv, ticks, within)
        model.cuda()
    reflect = "--reflect" in sys.argv
    if reflect:
        assert conditioned
        polarity = t.Generator(device="cuda").manual_seed(638000 + seed)
    coverage = "--coverage" in sys.argv
    if coverage:
        assert sequential and conditioned and "--varied" in sys.argv
        model.load_state_dict(t.load(f"runs/seq_varied_{seed}.pt", weights_only=True))
        model.requires_grad_(False)
        model.all_steps = True
        model.initial = nn.Linear(16, 64, device="cuda")
        nn.init.zeros_(model.initial.weight)
        nn.init.zeros_(model.initial.bias)
        t.manual_seed(946000 + seed)
    learned = "--learned-contact" in sys.argv
    if learned:
        from .learned_contact import Twins

        assert coverage
        with t.random.fork_rng(devices=[]):
            twins = Twins("--split-credit" in sys.argv)
    opt = t.optim.Adam([p for p in model.parameters() if p.requires_grad])
    q = t.tensor(np.array(grid()), device="cuda", dtype=t.float32)
    slow = "--delayed-only" in sys.argv
    mixed = slow or "--mixed" in sys.argv
    if mixed:
        assert curved
        qlag = t.tensor(np.array(list(delayed_grid())), device="cuda", dtype=q.dtype)
        rng = t.Generator(device="cuda").manual_seed(
            (713000 if sequential else 712000) + seed
        )
    carry = "--carry" in sys.argv
    if carry:
        assert within and not slow
        dynamics = t.tensor(np.array(list(carry_basis())), device="cuda", dtype=q.dtype)
    varied = "--varied" in sys.argv
    if varied:
        from .rigid_family import family

        assert (
            sequential
            and conditioned
            and not (
                within
                or retain
                or protected
                or ticks
                or reflect
                or slow
                or (model.all_steps and not coverage)
            )
        )
        plants = t.tensor(np.array(list(family())), device="cuda", dtype=q.dtype)
        draw = t.Generator(device="cuda").manual_seed(871000 + seed)
    n = 512
    a = t.tensor(F, device="cuda", dtype=t.float32)
    p = t.tensor(P, device="cuda", dtype=t.float32).expand(n, -1)

    def choose(j, ctx):
        seq = t.cat([ctx[:, None].expand(-1, len(P), -1), p[:, :, None]], 2)
        score = model.scores(h[:, None].expand(-1, len(P), -1), j, seq)
        return p.gather(1, score.argmax(1, keepdim=True))[:, 0]

    causal = "--causal" in sys.argv
    for i in range(4000):
        f = nn.functional.normalize(t.randn(n, 16, device="cuda"))
        g = t.rand(n, device="cuda") * 2 - 1
        h = model.eye(nn.functional.avg_pool2d(frames(f, g, False), 8))
        body = t.randint(2, (n,), device="cuda")
        basis = q[body]
        if mixed and i % 16 == 0:
            delayed = t.rand(n, 1, 1, device="cuda", generator=rng) < 0.5
            basis = t.where(delayed, qlag[body], basis)
            if varied:
                index = t.randint(len(plants), (n,), device="cuda", generator=draw)
                basis = plants[index, body + 2 * delayed.flatten().long()]
        if slow:
            basis = qlag[body]
        polarity_now = t.randint(2, (n, 1, 1), device="cuda") * 2 - 1
        sample = basis * polarity_now
        if not causal or i % 16 == 0:
            drive = sample
            if carry:
                response = dynamics[body + 2 * delayed.flatten().long()]
                direction = polarity_now.flatten()
                velocity = previous = t.zeros(n, device="cuda")
            if curved:
                curve = t.rand(n, device="cuda") * 2 - 0.5
            if causal:
                estimate = Response(n, "cuda")
        forecast = estimate.predict() if causal else drive[:, 0, 2]
        u = (
            p[0, t.randint(len(P), (n,), device="cuda")]
            if coverage
            else choose(0, forecast[:, None])
        )

        def motor(a):
            return (
                a * (1 + curve) / (1 + curve * a.abs() / float(P[-1])) if curved else a
            )

        z = motor(u) * drive[:, 0, 2]
        if carry:
            offset = (
                previous[:, None] * response[:, 3, :, 0]
                + velocity[:, None] * response[:, 4, :, 0]
            )
            z = z + offset[:, 2]
        if within:
            path = motor(u)[:, None] * drive[:, 0, :3]
            if carry:
                path = path + offset[:, : path.size(1)]
            model.sense(
                t.diff(path, dim=1, prepend=t.zeros_like(path[:, :1])),
                "--pool" in sys.argv,
            )
        v = choose(1, t.stack([u, z], 1))
        if extend and not coverage:
            v[: n // 2] = p[0, t.randint(len(P), (n // 2,), device="cuda")]
        if causal:
            estimate.observe(u, z)
        dz = motor(u) * drive[:, 0, 5] + motor(v) * drive[:, 1, 5] - z
        if carry:
            dz = dz + offset[:, 5]
        if within:
            path = (
                motor(u)[:, None] * drive[:, 0, :6]
                + motor(v)[:, None] * drive[:, 1, :6]
            )
            if carry:
                path = path + offset[:, : path.size(1)]
            model.sense(
                t.diff(path, dim=1, prepend=t.zeros_like(path[:, :1])),
                "--pool" in sys.argv,
            )
        w = a[t.randint(len(a), (n,), device="cuda")]
        if extend:
            count = n if coverage else n // 2
            hist = t.stack([u, z, v, dz], 1)[:count]
            ctx3 = t.cat(
                [hist[:, None].expand(-1, len(F), -1), a.expand(count, -1)[:, :, None]],
                2,
            )
            w[:count] = a[
                model.scores(h[:count, None].expand(-1, len(F), -1), 2, ctx3).argmax(1)
            ]
        pos = (t.stack([motor(u), motor(v), motor(w)], 1) * drive[:, :, -1]).sum(
            1, keepdim=True
        )
        if carry:
            pos = pos + offset[:, -1:]
            inputs = t.stack(
                [
                    direction * motor(u),
                    direction * motor(v),
                    direction * motor(w),
                    previous,
                    velocity,
                ],
                1,
            )
            velocity = (inputs * response[:, :, -1, 1]).sum(1)
            previous = inputs[:, 2]
        event = (2 * ((g[:, None] - pos) / 2).sin().abs() <= 0.21).float()
        ctx = t.stack([u, z, v, dz, w], 1)
        if learned:
            events = t.cat([ctx, pos - (z + dz)[:, None]], 1)
            twins.step(model.heads[0], h, forecast, events, event, p[0])
            model.observe(events)
            if i % 1000 == 0:
                print(seed, i, flush=True)
            continue
        bce = nn.functional.binary_cross_entropy_with_logits
        if retain:
            loss = sum(
                retained_loss(
                    model.scores(h, j, c)[:, None],
                    event,
                    prior[j - 1](t.cat([h, c], 1)),
                    uniform,
                )
                for j, c in ((1, ctx[:, :3]), (2, ctx))
            )
        else:
            loss = bce(model.scores(h, 2, ctx)[:, None], event)
            if extend:
                loss = loss + bce(model.scores(h, 1, ctx[:, :3])[:, None], event)
            else:
                loss = (
                    loss
                    + bce(model.contact(t.cat([h, pos], 1)), event)
                    + (model.motion(ctx) - pos).square().mean()
                )
        if conditioned and model.all_steps and model.context is not None:
            first = t.stack([forecast, u], 1)
            loss = loss + bce(model.scores(h, 0, first)[:, None], event)
        opt.zero_grad()
        # Before the first observation no trainable path is active if protected.
        if not ((protected or coverage) and i == 0):
            loss.backward()
            opt.step()
        if conditioned:
            events = t.cat([ctx, pos - (z + dz)[:, None]], 1)
            if ticks:
                commands = events[:, ::2]
                path = (
                    t.stack([motor(u), motor(v), motor(w)], 1)[:, :, None] * drive
                ).sum(1)
                events = proprio(
                    commands,
                    t.diff(path, dim=1, prepend=t.zeros_like(path[:, :1])),
                    "--pool" in sys.argv,
                )
            model.observe(reflect_commands(events, polarity) if reflect else events)
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    if learned:
        assert not twins.loss
        for m in twins.models:
            label = (
                f"split_{int(m.centered)}"
                if twins.split
                else f"synapses_{int(m.blind)}"
            )
            t.save(m.cpu().state_dict(), f"runs/{label}_{seed}.pt")
        return
    name = "extend" if extend else "terminal"
    if causal:
        name = "causal_" + name
    if curved:
        name = "slow" if slow else "mixed" if mixed else "curved"
    if conditioned:
        name = (
            "allsteps" if model.all_steps else "reflect" if reflect else "conditioned"
        )
    if sequential:
        name = "seq_" + ("protected" if protected else name)
    if retain:
        name = "seq_uniform" if uniform else "seq_retain"
    if ticks:
        name = "seq_pool" if "--pool" in sys.argv else "seq_ticks"
    if within:
        name = "seq_withinpool" if "--pool" in sys.argv else "seq_within"
    if carry:
        name = "seq_carrypool" if "--pool" in sys.argv else "seq_carry"
    if varied:
        name = "seq_coverage" if coverage else "seq_varied"
    if coverage:
        original = t.load(
            f"runs/seq_varied_{seed}.pt", weights_only=True, map_location="cpu"
        )
        current = model.cpu().state_dict()
        assert current.keys() - original.keys() == {"initial.bias", "initial.weight"}
        assert all(t.equal(value, current[key]) for key, value in original.items())
    t.save(model.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in [int(x) for x in sys.argv[1:] if x.isdigit()] or (1, 2):
        train(seed)
