"""Use an existing motor head to measure discrepancies between two views."""

import torch as t
from torch import nn


def contexts(src):
    basis, actions = src
    gain = basis.square().mean().sqrt()
    a = actions.repeat(2, 1)
    return t.stack([t.stack([-gain, gain])[:, None].expand_as(a), a], -1)


def scores(head, ctx, view):
    x = view.reshape(-1, 1, 1, view.shape[-1]).expand(-1, *ctx.shape[:2], -1)
    return head(t.cat([x, ctx.expand(len(x), -1, -1, -1)], -1)).squeeze(-1)


def divergence(pred, ref):
    return (
        nn.functional.kl_div(
            pred.log_softmax(-1), ref.detach().softmax(-1), reduction="none"
        )
        .sum(-1)
        .mean()
    )
