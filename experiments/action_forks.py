"""Isolated MuJoCo forks. No branch supplies a training target or changes live state."""

from copy import copy
import numpy as np
import torch as t
from .rotor import P, F
from .spring import contact
from .asymmetric import drive
from .picture_run import choose


def counts(scores, ok):
    wins = ok[:, :, None] & ~ok[:, None, :]
    gap = scores[:, :, None] - scores[:, None, :]
    pairs = wins.sum((1, 2))
    rank = (((gap > 0) + 0.5 * (gap == 0)) * wins).sum((1, 2))
    mixed = pairs > 0
    top = ok[np.arange(len(ok)), scores.argmax(1)]
    return [
        len(ok),
        int(top.sum()),
        int(ok.any(1).sum()),
        int(mixed.sum()),
        float((rank[mixed] / pairs[mixed]).sum()),
    ], top


def fork(arm, control, j, index, h, history, target, c, signs, spring, linear):
    menus = (P, P, F)
    actions = t.tensor(menus[j], dtype=h.dtype)
    k = len(actions)
    brain = copy(control)
    brain.context = control.context[index]
    x = h[index]
    pre = history[index]
    inputs = t.cat(
        [pre[:, None].expand(-1, k, -1), actions.expand(len(x), -1)[:, :, None]], 2
    )
    scores = brain.scores(x[:, None].expand(-1, k, -1), j, inputs).numpy()
    brain.context = brain.context.repeat_interleave(k, 0)
    x = x.repeat_interleave(k, 0)
    history = pre.repeat_interleave(k, 0) if j else x[:, :0]
    arm.state = arm.state[index].repeat(k, axis=0)
    for step in range(j, 3):
        cmd = (
            actions.repeat(len(index))[:, None]
            if step == j
            else choose(brain, x, step, history, menus[step])
        )
        raw = drive(cmd[:, 0].numpy().astype(float), c[index].repeat(k), False) * signs[
            index
        ].repeat(k)
        delta = arm.advance(raw, (3, 3, 8)[step])
        history = t.cat([history, cmd, t.tensor(delta).float()[:, None]], 1)
    pos = arm.state[:, 1:3].sum(1) if spring else arm.state[:, 1]
    return counts(scores, contact(linear, target[index, None], pos.reshape(-1, k)))
