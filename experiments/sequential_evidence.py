"""Synthetic simulator between decisions. Only retina, body and light enter the model."""

import torch as t
from .contact_world.world import TIP, SLOW, DWELL, MEAL, HARM, TASTE, DRAIN, START


class Evidence:
    def __init__(self, m, continuous=False):
        self.continuous = continuous
        self.m = m
        self.motor = hasattr(m, "offset")
        self.graph = None
        self.steps = 0

    @t.no_grad()
    def __call__(self, x, s, pos, p, shade, coin, regime, initial):
        near = (
            2
            * ((pos[:, :, None, :, None] - p[None, None, :, None, :, 0]) * 0.5)
            .sin()
            .abs()
            <= TIP + p.new_tensor([0.105, 0.105, 0.06])[:, None]
        )
        contacts = (
            (near & (p[None, None, :, None, :, 1].abs() < SLOW))
            .unfold(-1, DWELL, 1)
            .all(-1)
            .any(-1)
        )
        if self.motor:
            contacts[:, 0] = False
        args = (x, s, contacts, shade, coin, regime, initial)
        if not x.is_cuda or self.steps < 3:
            self.steps += 1
            return self.roll(*args)
        if self.graph is None:
            self.inputs = [v.clone() for v in args]
            self.graph = t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph):
                self.commands = self.roll(*self.inputs)
        for buf, v in zip(self.inputs, args):
            buf.copy_(v)
        self.graph.replay()
        if self.continuous:
            s.copy_(self.inputs[1])
        return self.commands.clone()

    def roll(self, x, s, contact, shade, coin, regime, initial):
        m = self.m
        n, l = x.shape[:2]
        z = (
            (x @ m.focus.flatten(0, 1).T)
            .reshape(n, l, 2, 33, 4)
            .transpose(2, 3)
            .flatten(3)
        )
        if self.motor:
            z = z + m.offset
        h = x.new_zeros(1, n, 16)
        sign = 2 * initial[:, 0] - 1
        r = regime[:, 0]
        out = []
        if self.continuous:
            s[:, 0] = START
        for j in range(l):
            store = s[:, j]
            score = m.predict(
                h[0, :, None].expand(-1, 33, -1), z[:, j], store[:, None].expand(-1, 33)
            )
            a = score[..., 0].argmax(-1)
            out.append(a)
            take = contact[:, j].gather(1, a[:, None, None].expand(-1, 1, 3))[:, 0]
            delta = (
                take[:, 0] * t.where((sign > 0) | (r == 2), MEAL, -HARM)
                + take[:, 1] * t.where((sign < 0) | (r == 2), MEAL, -HARM)
                + take[:, 2] * (TASTE * sign)
            )
            if self.continuous and j + 1 < l:
                s[:, j + 1] = t.where(
                    store > 0, (store - 32 * DRAIN + delta).clamp(0, 1), 0.0
                )
            dark = shade[:, j] & take[:, :2].any(-1)
            sign = t.where(dark & coin[:, j] & (r != 0), -sign, sign)
            chosen = z[:, j].gather(1, a[:, None, None].expand(-1, 1, 8))[:, 0]
            obs = m.trace(chosen, a, store, delta, (~dark).float())
            _, h = m.cell(obs[:, None], h)
        return t.stack(out, 1)
