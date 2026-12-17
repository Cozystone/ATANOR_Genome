"""Persistent parallel sensory scenes. No pulse, repeat or success labels."""

import sys
import torch as t
from .free_history import (
    WIDTH,
    APART,
    SLOW,
    DWELL,
    TIP,
    MEAL,
    HARM,
    TASTE,
    DRAIN,
    CENTRES,
    nn_pad,
)
from .free_assay import load, ContactWorld
from .rest_motor import alphabet


def traces():
    paths = []
    for seq in alphabet():
        w = ContactWorld()
        w.reset(0)
        origin = w.data.qpos[0]
        row = []
        for u in seq:
            w.step(u)
            row.append([w.data.qpos[0] - origin, w.data.qvel[0]])
        paths.append(row + [row[-1]] * (32 - len(seq)))
    return t.tensor(paths, dtype=t.float32)


def train(seed, arm="persistent"):
    sensory = arm == "sensory"
    if sensory:
        arm = "clock"
    channel = arm == "channel"
    if channel:
        arm = "clock"
    covered = arm == "covered"
    realized = arm == "realized"
    calibrate = covered or realized or arm == "cost"
    if calibrate:
        arm = "clock"
    t.manual_seed(seed)
    from .contact_world.world import GAP, DEADLINE

    m = load(seed, "history2").train().cuda()
    continuing = arm in ("polarity", "matched", "gain", "preserved", "state", "clock")
    if continuing:
        m.load_state_dict(
            t.load(
                f"runs/independent_contact_{seed}.pt",
                map_location="cuda",
                weights_only=True,
            )
        )
        m.requires_grad_(False)
        if arm in ("gain", "preserved", "state", "clock"):
            from .forecast_gain import Modulated

            m.cell = Modulated(m.cell)
        else:
            m.cell.requires_grad_(True)
    if sensory:
        from copy import deepcopy
        from .symmetric import tie

        m.load_state_dict(
            t.load(
                f"runs/clock_contact_{seed}.pt", map_location="cuda", weights_only=True
            )
        )
        tie(m)
        anchor = deepcopy(m.cell).requires_grad_(False)
    if channel:
        from .symmetric import tie

        tie(m)
    if calibrate:
        m.load_state_dict(
            t.load(
                f"runs/clock_contact_{seed}.pt", map_location="cuda", weights_only=True
            )
        )
        m.requires_grad_(False)
        from .long_forecast import LongForecast

        m.head = LongForecast(m.head).cuda()
    n, l = 96, 24
    p = traces().cuda()
    duration = t.tensor(list(map(len, alphabet())), device="cuda")
    still = (t.arange(32, device="cuda") < duration[:, None]) & (p[..., 1].abs() < SLOW)
    c = p.new_tensor(CENTRES)
    width = p.new_tensor([0.16, 0.16, 0.09])
    radii = TIP + p.new_tensor([0.105, 0.105, 0.06])
    opt = t.optim.Adam(m.parameters(), capturable=True)

    def rand(*shape):
        return t.rand(*shape, device="cuda")

    @t.no_grad()
    def history():
        gaps = -rand(l, n, 4).clamp_min(1e-10).log()
        loc = (APART + (2 * t.pi - 4 * APART) * gaps / gaps.sum(2, True)).cumsum(2)
        layouts = loc[:, :, :3].gather(2, rand(l, n, 3).argsort(2))
        reg = (rand(n, 1) * 3).long()
        sign = (rand(n, 1) > 0.5).float() * 2 - 1
        shade = rand(l, n, 1) < 0.5
        coin = rand(l, n, 1) < 0.5
        draw, reliability = rand(l, n, 1), rand(1, n, 1)
        deliver = draw < (reliability if arm == "persistent" else 0.5)
        if calibrate:
            deliver = deliver | (reliability < 0.5)
        if continuing:
            corrupt = rand(l, n, 1) < (
                rand(1, n, 1) * rand(1, n, 1) / 2
                if channel
                else (
                    1 / 8
                    if arm in ("polarity", "gain", "preserved", "state", "clock")
                    else 0
                )
            )
        explore = (rand(l, n, 1) * 33).long()
        random = rand(l, n, 1) < 0.5
        h = p.new_zeros(1, n, WIDTH)
        pos = layouts[0]
        gap = duration.new_full((n, 1), GAP)
        unlit = reg < 0
        if realized:
            random = (
                rand(l, n, 1).argmax(0) == t.arange(l, device=p.device)[:, None, None]
            )
            age = t.zeros_like(gap)
            absent = unlit
        rows = []
        for i in range(l):
            dist = (pos[:, :, None] - c + t.pi) % (2 * t.pi) - t.pi
            b = (-0.5 * (dist / width[:, None]).square()).exp()
            x = t.stack([b[:, 0] + 0.6 * b[:, 2], b[:, 1]], 1)
            if realized:
                b[:, :, 2] *= ~absent
                x = t.stack([b[:, 0] + 0.6 * b[:, 2], b[:, 1]], 1)
            inside = (
                2 * ((pos[:, None, :, None] - p[:, None, :, 0]) / 2).sin().abs()
                <= radii[:, None]
            )
            hit = (inside & still[:, None, :]).unfold(-1, DWELL, 1).all(-1).any(-1)
            # Monotone rest-to-rest trajectories. A just-tasted bud needs release.
            if arm == "clock":
                blank = gap > 0
                x = x.masked_fill(blank[:, :, None], 0.0)
                hit = hit & ~blank[:, :, None]
            if i == 0:
                x.zero_()
                hit.zero_()
            else:
                hit[:, :, 2] &= ~locked
            if realized:
                hit[:, :, 2] &= ~absent
                hit &= duration[None, :, None] - DWELL + 1 + age[:, :, None] <= DEADLINE
            z = m.vision(x)
            actor = (
                m.head.base(t.cat([h[0, :, None].expand(-1, 33, -1), z], -1))
                if calibrate
                else m.predict(h[0], z)
            )
            a = t.where(
                random[i],
                explore[i],
                actor[..., 1].argmax(-1, keepdim=True),
            )
            gains = t.stack(
                [
                    t.where((sign > 0) | (reg == 2), MEAL, -HARM),
                    t.where((sign < 0) | (reg == 2), MEAL, -HARM),
                    TASTE * sign,
                ],
                2,
            )
            d = (gains * hit).sum(-1)
            terminal = hit[:, :, :2].any(-1)
            dark = terminal & shade[i]
            actual = d.gather(1, a)
            end = terminal.gather(1, a)
            sampled = hit[:, :, 2].gather(1, a)
            observed = t.where(sampled & ~deliver[i], 0.0, actual)
            clean = observed
            if continuing:
                inverted = t.where(end, MEAL - HARM - observed, -observed)
                observed = t.where(corrupt[i], inverted, observed)
            light = (~dark.gather(1, a)).float()
            if arm == "clock":
                light = t.where(blank & unlit, 0.0, light)
                elapsed = duration[a]
                dwell = (
                    (inside[:, :, :2] & still[:, None, :])
                    .any(2)
                    .unfold(-1, DWELL, 1)
                    .all(-1)
                )
                arrival = dwell.float().argmax(-1).gather(1, a) + DWELL
                if realized:
                    timeout = ~blank & ~end & (age + elapsed >= DEADLINE)
                    arrival = t.where(timeout, DEADLINE - age, arrival)
                    end = end | timeout
                    light = t.where(timeout, (~shade[i]).float(), light)
                    absent = (absent | sampled) & ~end
                    age = t.where(end | blank, 0, age + elapsed)
                gap = t.where(end, GAP - (elapsed - arrival), gap - elapsed)
                unlit = t.where(end, shade[i], unlit)
            tr = m.trace(z.gather(1, a[..., None].expand(-1, -1, 8)), observed, light)
            _, h = m.cell(tr, h)
            rows.append((x, a, d, observed, light, end, clean))
            sign = t.where(end & (light == 0) & coin[i] & (reg != 0), -sign, sign)
            rel = pos - p[a, -1, 0]
            locked = (
                (sampled if i == 0 else (sampled | locked))
                & (2 * (rel[:, 2:] / 2).sin().abs() <= radii[2])
                & ~end
            )
            pos = (
                t.where(end | blank, layouts[i], rel)
                if arm == "clock"
                else t.where(end, layouts[i], rel)
            )
        return [t.stack(col, 1) for col in zip(*rows)]

    def step():
        opt.zero_grad(set_to_none=True)
        x, a, d, observed, light, end, clean = history()
        z = m.vision(x)
        tr = m.trace(
            z.gather(2, a[..., None].expand(-1, -1, 1, 8)).squeeze(2),
            observed.squeeze(-1),
            light.squeeze(-1),
        )
        if not calibrate and arm in ("preserved", "state", "clock"):
            twin = m.trace(
                z.gather(2, a[..., None].expand(-1, -1, 1, 8)).squeeze(2),
                clean.squeeze(-1),
                light.squeeze(-1),
            )
            tr = t.cat([tr, twin], 0)
        states, _ = m.cell(tr)
        if not calibrate and arm in ("preserved", "state", "clock"):
            states, student = states.chunk(2, 0)
            with t.no_grad():
                ref = (anchor if sensory else m.cell.base)(twin)[0]
            if arm in ("state", "clock"):
                consistency = (student - ref).square().mean()
            else:
                teacher = m.predict(nn_pad(ref), z)
                consistency = (
                    (m.predict(nn_pad(student), z) - teacher)
                    .square()
                    .mean((0, 1, 2))
                    .sum()
                )
        y = m.predict(nn_pad(states), z)
        if calibrate:
            with t.no_grad():
                teacher = m.head.base(
                    t.cat([nn_pad(states)[:, :, None].expand(-1, -1, 33, -1), z], -1)
                )
        else:
            teacher = y
        near = d - duration * DRAIN
        selected = y[..., 1].gather(-1, a)
        target = near.gather(-1, a)[:, :-1] + (~end[:, :-1]) * teacher.detach()[
            :, 1:, :, 1
        ].amax(-1, keepdim=True)
        loss = (selected[:, :-1] - target).square().mean() + (
            y[..., 0] - near
        ).square().mean()
        if not calibrate and arm in ("preserved", "state", "clock"):
            loss = loss + consistency
        if realized:
            returns = near.gather(-1, a)
            acc = t.zeros_like(returns[:, 0])
            future = []
            for j in reversed(range(l)):
                acc = returns[:, j] + (~end[:, j]) * acc
                future.append(acc)
            valid = end.flip(1).int().cumsum(1).flip(1) > 0
            loss = (
                (selected - t.stack(future[::-1], 1)).square() * valid
            ).sum() / valid.sum().clamp_min(1)
        if covered:
            with t.no_grad():
                tr_all = m.trace(z, d, t.ones_like(d))
                last = nn_pad(states)[:, :, None].expand(-1, -1, 33, -1)
                _, post = m.cell(
                    tr_all.reshape(-1, 1, 12), last.reshape(1, -1, WIDTH).contiguous()
                )
                future = m.value(post).view_as(d)
                target = near + ((d != MEAL) & (d != -HARM)) * future
            loss = (y[..., 1] - target).square().mean() + (
                y[..., 1] - teacher[..., 1]
            ).square().mean()
        if sensory:
            loss = consistency + (y[..., 0] - near).square().mean()
        loss.backward()
        opt.step()
        return loss

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(5):
            step()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss = step()
    for i in range(6, 6000):
        graph.replay()
        if (i + 1) % 2000 == 0:
            print(seed, i + 1, loss.item(), flush=True)
    if calibrate:
        arm = "covered" if covered else "realized" if realized else "cost"
    if channel:
        arm = "channel"
    if sensory:
        arm = "sensory"
    t.save(m.state_dict(), f"runs/{arm}_contact_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]), *sys.argv[2:])
