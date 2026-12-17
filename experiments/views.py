"""Synthetic per-life sensor and streaming two-view second moment."""

import torch as t
from .surface_map import rotation
from .modulate import cues


class Views:
    def __init__(self, n, bank, mode):
        self.mode = mode
        self.gen = t.Generator().manual_seed(bank + 10000)
        self.mix = rotation(t.randn(n, 16, 16, generator=self.gen))
        self.stat = None
        self.previous = None

    def observe(self, raw):
        other = raw.clone()
        noise = t.randn(len(raw), 8, generator=self.gen)
        other[:, 8:] = t.nn.functional.normalize(noise, dim=1) / 2**0.5
        if self.mode == "clean_views":
            raw = raw.clone()
            raw[:, 8:] = 0
            other[:, 8:] = 0
        return (t.stack([raw, other], 1) @ self.mix).unbind(1)

    def encode(self, x, y, maps, test):
        z = (x + y) / 2
        if self.mode in ("two_views", "clean_views") or self.stat is None:
            return cues(z, maps).repeat(6 if test else 2, 1, 1)

        def apply(stat):
            return (z[:, None] @ stat).squeeze(1)

        a = apply(self.stat)
        data = t.cat([a, z, apply(self.stat.roll(1, 0))]) if test else a
        return (
            cues(data, maps)
            .reshape(-1, len(z), 2, 16)
            .repeat_interleave(2, 0)
            .flatten(0, 1)
        )

    def update(self, x, y):
        if self.mode in ("two_views", "clean_views"):
            return
        pair = (
            self.previous
            if self.mode == "lag_views" and self.previous is not None
            else y
        )
        xy = x[:, :, None] * pair[:, None, :]
        sym = xy + xy.transpose(1, 2)
        self.stat = sym if self.stat is None else self.stat + sym
        self.previous = y
