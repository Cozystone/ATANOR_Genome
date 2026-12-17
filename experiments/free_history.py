"""Matched sensor history development. Simulator state stays outside the agent."""

import sys
import torch as t
from .free_contact import Free, WIDTH, DRAIN, paths, CENTRES
from .contact_world.world import TIP, SLOW, DWELL, APART, HARM, MEAL, TASTE


def train(seed, context):
    t.manual_seed(seed)
    m = Free(context == 2).cuda()
    n, l = 96, 24
    opt = t.optim.Adam(m.parameters(), capturable=True)
    p = paths().cuda()
    c = t.tensor(CENTRES, device="cuda", dtype=t.float32)
    width = p.new_tensor([0.16, 0.16, 0.09])
    radii = p.new_tensor([0.105, 0.105, 0.06])
    duration = 16 + (t.arange(33, device="cuda") - 16).abs()
    valid = (t.arange(32, device="cuda") < duration[:, None]) & (
        p[:, :, 1].abs() < SLOW
    )

    def rand(*size):
        return t.rand(*size, device="cuda")

    @t.no_grad()
    def history():
        gaps = -rand(n, l, 4).clamp_min(1e-10).log()
        loc = (APART + (2 * t.pi - 4 * APART) * gaps / gaps.sum(2, True)).cumsum(2)
        pos = loc[:, :, :3].gather(2, rand(n, l, 3).argsort(2))
        dist = (pos[..., None] - c + t.pi) % (2 * t.pi) - t.pi
        b = (-0.5 * (dist / width[:, None]).square()).exp()
        x = t.stack([b[:, :, 0] + 0.6 * b[:, :, 2], b[:, :, 1]], 2)
        hit = (
            2 * ((pos[:, :, None, :, None] - p[:, None, :, 0]) / 2).sin().abs()
            <= TIP + radii[:, None]
        )
        hit = (hit & valid[:, None, :]).unfold(-1, DWELL, 1).all(-1).any(-1)
        x[:, 0] = 0
        hit[:, 0] = False
        reg = (rand(n, 1) * 3).long()
        sign = (rand(n, 1) > 0.5).float() * 2 - 1
        shade = rand(n, l, 1) < 0.5
        coin = rand(n, l, 1) < 0.5
        random = rand(n, l, 1) < 0.5
        explore = (rand(n, l, 1) * 33).long()
        z = m.vision(x)
        h = x.new_zeros(1, n, WIDTH)
        ds = []
        ls = []
        actions = []
        for i in range(l):
            pred = m.predict(h[0] if context else t.zeros_like(h[0]), z[:, i])
            a = t.where(
                random[:, i], explore[:, i], pred[..., 1].argmax(-1, keepdim=True)
            )
            gains = t.stack(
                [
                    t.where((sign > 0) | (reg == 2), MEAL, -HARM),
                    t.where((sign < 0) | (reg == 2), MEAL, -HARM),
                    TASTE * sign,
                ],
                2,
            )
            d = (gains * hit[:, i]).sum(-1)
            dark = hit[:, i, :, :2].any(-1) & shade[:, i]
            light = (~dark).float()
            sign = t.where(dark.gather(1, a) & coin[:, i] & (reg != 0), -sign, sign)
            tr = m.trace(
                z[:, i].gather(1, a[..., None].expand(-1, -1, 8)),
                d.gather(1, a),
                light.gather(1, a),
            )
            _, h = m.cell(tr, h)
            actions.append(a)
            ds.append(d)
            ls.append(light)
        return x, t.stack(actions, 1), t.stack(ds, 1), t.stack(ls, 1)

    def step():
        opt.zero_grad(set_to_none=True)
        x, a, d, lights = history()
        z = m.vision(x)
        tracks = m.trace(z, d, lights)
        past, _ = m.cell(
            tracks.gather(2, a[..., None].expand(-1, -1, 1, 12)).squeeze(2)
        )
        h = nn_pad(past)
        pred = m.predict(h, z)
        v = m.value(h).squeeze(-1)
        with t.no_grad():
            _, after = m.cell(
                tracks.reshape(-1, 1, 12),
                h[:, :, None].expand(-1, -1, 33, -1).reshape(1, -1, WIDTH).contiguous(),
            )
            near = d - duration * DRAIN
            target = near + ((d != MEAL) & (d != -HARM)) * m.value(after).view_as(d)
            selected = target.gather(-1, pred[..., 1].argmax(-1, keepdim=True)).squeeze(
                -1
            )
        loss = (
            (pred[..., 0] - near).square().mean()
            + (pred[..., 1] - target).square().mean()
            + (v - selected).square().mean()
        )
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
            print(seed, context, i + 1, loss.item(), flush=True)
    t.save(m.state_dict(), f"runs/freehistory_{seed}_{context}.pt")


def nn_pad(past):
    return t.nn.functional.pad(past[:, :-1], (0, 0, 1, 0))


if __name__ == "__main__":
    for context in ((2,) if "bias" in sys.argv else (1, 0)):
        train(int(sys.argv[1]), context)
