"""Directional recurrent state, not an object table. The weights are shared."""

import torch as t


def read(state, surface):
    return (surface[:, None, :] @ state).squeeze(1)


def step(cell, state, surface, observation):
    h = read(state, surface)
    _, new = cell(observation[:, None], h[None])
    return state + surface[:, :, None] * (new[0] - h)[:, None, :]
