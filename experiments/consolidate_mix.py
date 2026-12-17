"""Streaming per-coordinate consolidation trained from the next gradient."""

import torch as t
from torch import nn


class Consolidator:
    def __init__(self, model):
        w = nn.utils.parameters_to_vector(model.parameters()).detach()
        self.mean = w.clone()
        self.total = t.zeros_like(w)
        self.theta = nn.Parameter(w.new_zeros(3))
        self.opt = t.optim.Adam([self.theta])
        self.credit = None

    def step(self, model):
        # Called after the optimizer step, before clearing this batch's gradients.
        g = nn.utils.parameters_to_vector([p.grad for p in model.parameters()]).detach()
        if self.credit is not None:
            self.opt.zero_grad()
            self.theta.grad = self.credit.T @ g
            self.opt.step()
        w = nn.utils.parameters_to_vector(model.parameters()).detach()
        delta = w - self.mean
        a, b = [
            v / v.square().mean().sqrt().clamp_min(t.finfo(v.dtype).eps)
            for v in (delta, g)
        ]
        features = t.stack([a.abs(), b.abs(), a * b], 1)
        with t.no_grad():
            mass = (features @ self.theta).exp()
            self.total.add_(mass)
            rate = mass / self.total
            self.credit = features * (rate * (1 - rate) * delta)[:, None]
            self.mean.lerp_(w, rate)
