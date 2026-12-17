"""Training-only burst simulator. No privileged inputs to the neural controller."""

import torch as t
from .contact_world.world import TIP, SLOW, DWELL, MEAL, HARM, TASTE, DRAIN, DEADLINE


class Scenes:
    def __init__(self, m):
        self.m = m
        self.graph = None
        self.steps = 0

    @t.no_grad()
    def generate(self, *args):
        if not args[0].is_cuda or self.steps < 3:
            self.steps += 1
            return self.roll(*args)
        if self.graph is None:
            self.inputs = [v.clone() for v in args]
            self.graph = t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph):
                self.batch = self.roll(*self.inputs)
        for buf, v in zip(self.inputs, args):
            buf.copy_(v)
        self.graph.replay()
        return tuple(v.clone() for v in self.batch)

    def roll(self, p, c, layouts, s, shade, coin, regime, initial):
        n, l = s.shape
        m = self.m
        h = s.new_zeros(1, n, 16)
        sign = 2 * initial[:, 0] - 1
        r = regime[:, 0]
        pos = layouts[:, 0]
        alive = t.ones_like(pos, dtype=t.bool)
        age = t.zeros_like(sign)
        commands = t.arange(33, device=p.device)
        pulse = 16 + (commands - 16).abs()
        shift = p[commands, pulse - 1, 0]
        slow = p[:, None, :, 1].abs() < SLOW
        times = t.arange(1, 33, device=p.device)
        widths = t.stack((c[0] * 0 + 0.16, c[0] * 0 + 0.16, c[0] * 0 + 0.09))
        radii = t.stack((c[0] * 0 + 0.105, c[0] * 0 + 0.105, c[0] * 0 + 0.06))
        batch = []
        for j in range(l):
            angle = (pos[..., None] - c + t.pi) % (2 * t.pi) - t.pi
            peak = (-0.5 * (angle / widths[:, None]).square()).exp() * alive[..., None]
            x = t.stack((peak[:, 0] + 0.6 * peak[:, 2], peak[:, 1]), 1)
            z = m.sense(x[:, None], commands)
            store = s[:, j]
            scores = m.predict(
                h[0, :, None].expand(-1, 33, -1), z, store[:, None].expand(-1, 33)
            )
            a = scores[..., 0].argmax(-1)
            dist = 2 * ((pos[:, None, :, None] - p[:, None, :, 0]) * 0.5).sin().abs()
            valid = (times <= pulse[:, None]) & (age[:, None, None] + times <= DEADLINE)
            here = (dist <= TIP + radii[:, None]) & slow & valid[:, :, None]
            hits = here.unfold(-1, DWELL, 1).all(-1).any(-1) & alive[:, None]
            gain = t.stack(
                (
                    t.where((sign > 0) | (r == 2), MEAL, -HARM),
                    t.where((sign < 0) | (r == 2), MEAL, -HARM),
                    TASTE * sign,
                ),
                1,
            )
            d = (hits * gain[:, None]).sum(-1)
            outs = (store[:, None] - 32 * DRAIN + d).clamp(0, 1)
            reset = hits[:, :, :2].any(-1) | (age[:, None] + pulse >= DEADLINE)
            dark = reset & shade[:, j, None]

            def pick(u):
                return u.gather(1, a[:, None]).squeeze(1)

            lamp = (~dark).float()
            batch.append((x, a, pick(outs), pick(lamp), outs, lamp, d))
            obs = m.trace(
                z.gather(1, a[:, None, None].expand(-1, 1, 8))[:, 0],
                a,
                store,
                pick(d),
                pick(lamp),
            )
            _, h = m.cell(obs[:, None], h)
            sign = t.where(pick(dark) & coin[:, j] & (r != 0), -sign, sign)
            new = pick(reset)
            age = t.where(new, 0, age + pulse[a])
            alive = new[:, None] | (
                alive & ~hits.gather(1, a[:, None, None].expand(-1, 1, 3))[:, 0]
            )
            pos = t.where(
                new[:, None], layouts[:, min(l - 1, j + 1)], pos - shift[a, None]
            )
        x, a, end, light, outs, lights, d = [t.stack(row, 1) for row in zip(*batch)]
        return x, a, s, end, light, outs, lights, d
