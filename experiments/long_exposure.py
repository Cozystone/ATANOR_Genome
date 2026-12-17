"""Equal observations and optimizer steps. Only neural continuity differs."""

import sys
import torch as t
from torch import nn
from .modulate import batch, load, variant, recall, individual_risk, movement_errors


def boundary(state, context, carry):
    if carry:
        return state.detach(), context.detach()
    return t.zeros_like(state), t.zeros_like(context)


def train(seed, name):
    assert name in (
        "continued",
        "segmented",
        "agreement",
        "crossed",
        "self_weight",
        "random_weight",
        "both_moves",
        "first_only",
        "renewal",
        "periodic",
    )
    t.manual_seed(493000 + seed)
    core, maps = load(seed)
    model = variant(name)
    if name == "crossed":
        model.scramble.manual_seed(508000 + seed)
    if hasattr(model, "response_head"):
        predictor = model.response_head
        opt = t.optim.Adam(model.parameters())
    elif hasattr(model, "feedback"):
        if model.shuffle_prior is not None:
            model.shuffle_prior.manual_seed(510000 + seed)
        predictor = model.motor_head
        opt = t.optim.Adam(model.parameters())
    else:
        predictor = nn.Linear(16, 1)
        opt = t.optim.Adam([*model.parameters(), *predictor.parameters()])
    t.manual_seed(507000 + seed)
    timing = None
    if name in ("renewal", "periodic"):
        timing = (t.Generator().manual_seed(514000 + seed), name == "periodic")
    for i in range(333):
        cue, obs = batch(64, 192, maps, long_schedule=True, timing=timing)
        state = t.zeros(64, 2, 16, 16)
        context = t.zeros(64, 2, 16)
        for start in (0, 64, 128):
            if start:
                state, context = boundary(state, context, name != "segmented")
            errors = []
            for j in range(start, start + 64):
                h = recall(state, cue[:, j])
                forecast = predictor(h)
                weights = model.weights(context)
                if hasattr(model, "response_head"):
                    risk = movement_errors(forecast, obs[:, j]).mean(-1)
                    errors.append((weights * risk).sum(1))
                else:
                    errors.append(individual_risk(forecast, weights, obs[:, j]))
                state, context = model.update(
                    core.cell, state, cue[:, j], h, obs[:, j], context
                )
            loss = t.stack(errors).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (i + 1) % 111 == 0:
            print(name, seed, i + 1, loss.item(), flush=True)
    t.save(model.state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]), sys.argv[2])
