"""Shared recurrent modulation of frozen surface projections."""

import torch as t
from torch import nn
from .surface_state import read, step
from .surface_map import rotation, wiring, paired_render, encode
from .volatility import Controller, motions, signals
from .ongoing import mechanics, remaining


def movement_errors(coeff, obs):
    u = obs[:, None, 0]
    v = obs[:, None, 4]
    early = coeff[..., 0] * u - obs[:, 1:4].sum(1, True)
    late = coeff[..., 1] * u + coeff[..., 2] * v - obs[:, None, 5]
    return t.stack([early, late], -1).square()


class Modulator(nn.Module):
    def __init__(self, competitive=False, interaction=False, tied=False):
        super().__init__()
        self.stop_write = False
        self.tied = tied
        self.interaction = interaction
        self.competitive = competitive or interaction or tied
        self.cell = nn.GRUCell(22, 16)
        self.out = nn.Linear(16, 2)

    def weights(self, context):
        if hasattr(self, "innovation"):
            return context[..., 16].softmax(1)
        return self.out(context)[..., 0].softmax(1)

    def writes(self, context):
        if self.tied:
            return self.weights(context)
        logits = self.out(context)[..., 1]
        return logits.softmax(1) if self.competitive else logits.sigmoid()

    def update(self, core, state, cue, h, obs, context, full=False):
        data = obs[:, None].expand(-1, 2, -1)
        prop = step(
            core, state.flatten(0, 1), cue.flatten(0, 1), data.flatten(0, 1)
        ).reshape_as(state)
        if hasattr(self, "response_head"):
            with t.no_grad():
                discrepancies = movement_errors(self.response_head(h), obs)
                if self.early_only:
                    discrepancies[..., 1] = 0
            h = h + discrepancies @ self.response_gain
        if hasattr(self, "feedback"):
            with t.no_grad():
                prior = self.weights(context).unsqueeze(-1)
                if getattr(self, "neutral", False):
                    prior = t.full_like(prior, 0.5)
                if self.shuffle_prior is not None:
                    mask = t.rand(len(h), 1, 1, generator=self.shuffle_prior) < 0.5
                    prior = t.where(mask, prior.flip(1), prior)
                err = (
                    self.motor_head(h) * data[..., :1] - data[..., 1:4].sum(-1, True)
                ).square()
            h = h + t.cat([prior, err, prior * err], -1) @ self.feedback
        if hasattr(self, "agreement"):
            product = h * recall(prop, cue)
            if self.scramble is not None:
                mask = t.rand(len(h), 1, 1, generator=self.scramble) < 0.5
                product = t.where(mask, product.flip(1), product)
            h = h + self.agreement * product
        if hasattr(self, "monitor") and not self.muted:
            with t.no_grad():
                drift = (self.monitor(recall(prop, cue)) - self.monitor(h)).square()
                if self.exchange is not None:
                    mask = t.rand(len(h), 1, 1, generator=self.exchange) < 0.5
                    drift = t.where(mask, drift.flip(1), drift)
            h = h + self.gain * drift
        if hasattr(self, "forecast"):
            error = (
                self.forecast(h) * data[..., :1] - data[..., 1:4].sum(-1, True)
            ).square()
            if self.relative:
                error = error - error.flip(1)
            if self.swap is not None:
                mask = t.rand(len(h), 1, 1, generator=self.swap) < 0.5
                error = t.where(mask, error.flip(1), error)
            h = error.expand_as(h)
        if self.interaction:
            h = h * (
                data[..., :1] * data[..., 1:4].sum(-1, True)
                + data[..., 4:5] * data[..., 5:]
            )
        if hasattr(self, "innovation"):
            last = context[..., 16]
            context = context[..., :16]
        context = self.cell(
            t.cat([h, data], 2).flatten(0, 1), context.flatten(0, 1)
        ).reshape_as(context)
        if hasattr(self, "innovation"):
            with t.no_grad():
                error = (
                    self.sense(h).squeeze(-1) * obs[:, :1] - obs[:, 1:4].sum(-1, True)
                ).square()
            out = self.out(context)
            logit = out[..., 0] + self.innovation * error
            if self.persist:
                logit = logit + last * out[..., 1].sigmoid()
            context = t.cat((context, logit.unsqueeze(-1)), 2)
        w = self.writes(context)
        if self.stop_write:
            w = w.detach()
        if full:
            return prop, context
        return state + w[:, :, None, None] * (prop - state), context


def load(seed):
    core = Controller()
    core.load_state_dict(
        t.load(f"runs/volatility_{seed}.pt", map_location="cpu", weights_only=True)
    )
    maps = t.stack(
        [t.load(f"runs/factor{f}_{seed}.pt", weights_only=True) for f in (0, 1)]
    )
    return core.requires_grad_(False), maps


def cues(x, maps):
    return t.nn.functional.normalize(t.einsum("...i,kij->...kj", x, maps), dim=-1)


def recall(state, cue):
    return read(state.flatten(0, 1), cue.flatten(0, 1)).reshape(-1, 2, 16)


def reversals(n, length, rng, periodic):
    events = t.rand(n, length - 1, generator=rng) < 1 / 32
    phase = t.randint(length - 1, (n, 1), generator=rng)
    if periodic:
        count = events.sum(1, keepdim=True)
        changes = (count * t.arange(length) + phase) // (length - 1)
    else:
        changes = t.nn.functional.pad(events.long().cumsum(1), (1, 0))
    return changes % 2


def batch(
    n,
    l,
    maps,
    shifts=None,
    stream=False,
    recurrence=None,
    long_schedule=False,
    timing=None,
):
    i = t.arange(n)[:, None]
    a, b = rotation(t.randn(2, n, 4, 4)).unbind()
    j, k = t.randint(4, (2, n, l))
    x = paired_render(a[i, j], b[i, k], t.randn(n, l, 8), wiring())
    which = (
        t.randint(2, (n, 1)) + (t.arange(l) >= t.randint(l // 4, 3 * l // 4, (n, 1)))
    ) % 2
    if long_schedule:
        assert l == 192 and shifts is None and recurrence is None
        on, off = t.randint(32, 96, (2, n, 1))
        middle = (t.arange(l) >= on) & (t.arange(l) < off + 64)
        which = which[:, :1] ^ middle.long()
    if shifts is not None:
        which = which.gather(
            1, (t.arange(l) + t.randint(l, (n, 1), generator=shifts)) % l
        )
    if recurrence is not None:
        which = t.where(
            t.randint(2, (n, 1), generator=recurrence).bool(), which, which[:, :1]
        )
    if timing is not None:
        assert long_schedule and shifts is None and recurrence is None
        which = which[:, :1] ^ reversals(n, l, *timing)
    item = t.where(which == 0, j, k)
    volatile = (t.rand(n, 2, 4).argsort(-1) < 2)[i, which, item]
    fixed = t.randint(2, (n, 2, 4))[i, which, item]
    sign = t.where(volatile, t.randint(2, (n, l)), fixed).float().unsqueeze(-1) * 2 - 1
    u, v = t.randint(3, (2, n, l, 1)).float() - 1
    body = t.randint(2, (n,))
    if stream:
        return cues(x, maps), body, u, v, sign
    obs = motions(mechanics()[body], u, v, sign)
    return cues(x, maps), signals(u, obs[:, :, :3], remaining(u) * v, obs[:, :, 3:4])


def train(
    seed,
    recurring=False,
    competitive=False,
    interaction=False,
    tied=False,
    local=None,
    stop_write=False,
    risk=False,
    uncertain=False,
    monitor=None,
    evidence=None,
):
    recurrence = t.Generator().manual_seed(506000 + seed) if uncertain else None
    if evidence or uncertain:
        risk = True
    if monitor:
        assert monitor in ("prospective", "exchanged") and not (
            local or interaction or stop_write
        )
        risk = True
    if local or stop_write or risk:
        tied = True
    competitive = competitive or interaction or tied
    recurring = recurring or competitive
    shifts = t.Generator().manual_seed(495000 + seed) if recurring else None
    name = (
        "interaction"
        if interaction
        else "competitive"
        if competitive
        else "recurring"
        if recurring
        else "modulate"
    )
    if tied:
        name = "shared_" + name
    t.manual_seed(493000 + seed)
    core, maps = load(seed)
    model = Modulator(competitive, interaction, tied)
    predictor = nn.Linear(16, 1)
    opt = t.optim.Adam([*model.parameters(), *predictor.parameters()])
    if local:
        name = local
        model.relative = local in ("relative", "misassigned")
        model.forecast = predictor
        model.swap = (
            t.Generator().manual_seed(498000 + seed)
            if name in ("swapped", "misassigned")
            else None
        )
    if stop_write:
        assert name in ("local_error", "shared_competitive")
        model.stop_write = True
        name = "stop_" + name
    if risk:
        assert name in ("local_error", "shared_competitive", "relative", "misassigned")
        name = "risk_" + name
    if monitor:
        name = monitor
        attach(model, predictor, name, 502000 + seed)
        opt.add_param_group({"params": [model.gain]})
    if evidence:
        assert name == "risk_shared_competitive"
        name = evidence
        attach_evidence(model, predictor, name)
        opt.add_param_group({"params": [model.innovation]})
    if uncertain:
        assert name == "risk_shared_competitive"
        name = "uncertain"
    n, l = 64, 64
    for i in range(1000):
        cue, obs = batch(n, l, maps, shifts, recurrence=recurrence)
        state = t.zeros(n, 2, 16, 16)
        context = t.zeros(n, 2, 17 if evidence else 16)
        seq = []
        for j in range(l):
            h = recall(state, cue[:, j])
            if risk:
                seq.append(
                    individual_risk(predictor(h), model.weights(context), obs[:, j])
                )
            else:
                seq.append((h * model.weights(context).unsqueeze(-1)).sum(1))
            state, context = model.update(
                core.cell, state, cue[:, j], h, obs[:, j], context
            )
        loss = (
            t.stack(seq).mean()
            if risk
            else (
                (
                    predictor(t.stack(seq, 1)) * obs[:, :, :1]
                    - obs[:, :, 1:4].sum(-1, True)
                )
                .square()
                .mean()
            )
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 249:
            print(seed, i + 1, loss.item(), flush=True)
    t.save(model.state_dict(), f"runs/{name}_{seed}.pt")


def individual_risk(predictions, weights, obs):
    errors = predictions.squeeze(-1) * obs[:, :1] - obs[:, 1:4].sum(-1, True)
    return (weights * errors.square()).sum(1)


def attach(model, predictor, name, seed):
    model.monitor = predictor
    model.gain = nn.Parameter(t.zeros(16))
    model.exchange = t.Generator().manual_seed(seed) if name == "exchanged" else None
    model.muted = False


def attach_evidence(model, predictor, name):
    model.sense = predictor
    model.persist = name == "persistent"
    model.innovation = nn.Parameter(t.zeros(()))


def variant(name):
    if name in (
        "both_moves",
        "first_only",
        "renewal",
        "periodic",
        "own_pair",
        "yoked_pair",
    ):
        m = Modulator(tied=True)
        m.response_head = nn.Linear(16, 3)
        m.response_gain = nn.Parameter(t.zeros(2, 16))
        m.early_only = name == "first_only"
        return m
    if name in ("self_weight", "random_weight"):
        m = Modulator(tied=True)
        m.feedback = nn.Parameter(t.zeros(3, 16))
        m.motor_head = nn.Linear(16, 1)
        m.shuffle_prior = (
            t.Generator().manual_seed(511000) if name == "random_weight" else None
        )
        return m
    if name in ("agreement", "crossed"):
        m = Modulator(tied=True)
        m.agreement = nn.Parameter(t.zeros(16))
        m.scramble = t.Generator().manual_seed(509000) if name == "crossed" else None
        return m
    if name in ("continued", "segmented"):
        return Modulator(tied=True)
    if name == "uncertain":
        return Modulator(tied=True)
    if name in ("persistent", "immediate"):
        model = Modulator(tied=True)
        attach_evidence(model, nn.Linear(16, 1), name)
        return model
    if name in ("prospective", "exchanged"):
        m = Modulator(tied=True)
        attach(m, nn.Linear(16, 1), name, 503000)
        return m
    if name.startswith("risk_"):
        return variant(name[5:])
    if name.startswith("stop_"):
        m = variant(name[5:])
        m.stop_write = True
        return m
    if name in ("local_error", "swapped", "relative", "misassigned"):
        model = Modulator(tied=True)
        model.relative = name in ("relative", "misassigned")
        model.forecast = nn.Linear(16, 1)
        model.swap = (
            t.Generator().manual_seed(499000)
            if name in ("swapped", "misassigned")
            else None
        )
        return model
    if name in ("own_first", "permuted_first"):
        return Modulator(tied=True)
    base = name.removeprefix("shared_")
    return Modulator(base == "competitive", base == "interaction", base != name)
