"""Learn a per-life displacement-to-feature weight from future outcomes."""

import numpy as np
import torch as t
from torch import nn
from .contact_timing import Conditioned, Gates, Remap, family, scene, ContactTiming


class Rule(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(25, 32), nn.SiLU(), nn.Linear(32, 34))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, weight, view, history, last, logit, label):
        signals = t.stack([last, logit.sigmoid(), label], -1)
        retain, change = self.net(t.cat([view, history, signals], -1)).chunk(2, -1)
        return retain.sigmoid() * weight + change.tanh()


def rollout(rule, brain, gates, remap, batch, mode):
    x, y, extra, d, hist, event, _ = batch
    n = x.shape[2]
    r, w = gates(x, y, extra)
    state = t.zeros_like(x[0, 0])
    weight = t.zeros_like(state)
    contexts = brain.context
    scores = []
    for i, (step, u, label, ctx) in enumerate(
        zip(d, hist.split(n), event.split(n), contexts.split(n))
    ):
        h = t.lerp(x[0, i], state, r[i])
        brain.context = ctx
        score = brain.scores(h, 2, u)
        scores.append(score)
        state = t.lerp(state, x[1, i], w[i])
        for z in step.split(1, 1):
            state = remap(state, -z) - weight * z
        if mode != "zero":
            weight = rule(
                weight,
                h,
                u,
                step[:, -1],
                score,
                label.roll(1) if mode == "shuffle" else label,
            )
    brain.context = contexts
    return nn.functional.binary_cross_entropy_with_logits(t.cat(scores), event)


def train(seed):
    brain = Conditioned(seed, "direct", "causal_")
    brain.enable()
    gates = Gates()
    remap = Remap()
    for m, key in [
        (brain, "seq_varied"),
        (gates, "contact_timing_0"),
        (remap, "remap"),
    ]:
        m.load_state_dict(t.load(f"runs/{key}_{seed}.pt", weights_only=True))
        m.cuda().requires_grad_(False)
    t.manual_seed(397000 + seed)
    rule = Rule().cuda()
    opt = t.optim.Adam(rule.parameters())
    basis = t.tensor(np.array(list(family())), device="cuda", dtype=t.float32).reshape(
        -1, 3, 14
    )[:, :, [2, 5, 13]]
    t.manual_seed(395000 + seed)
    rng = np.random.default_rng(395000 + seed)
    for i in range(1000):
        batch = scene(rng, basis, brain)
        loss = rollout(rule, brain, gates, remap, batch, "own")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(rule.state_dict(), f"runs/meta_motion_{seed}.pt")
    with t.no_grad():
        t.manual_seed(396000 + seed)
        rng = np.random.default_rng(396000 + seed)
        stats = []
        for _ in range(64):
            batch = scene(rng, basis, brain)
            stats.append(
                t.stack(
                    [
                        rollout(rule, brain, gates, remap, batch, m)
                        for m in ("zero", "own", "shuffle")
                    ]
                )
            )
        print(seed, "held", t.stack(stats).mean(0).tolist(), flush=True)


class MetaMotion(ContactTiming):
    lanes = [1, 4]
    cross = True

    def __init__(self, seed, code, n, spring):
        super().__init__(seed, code, n, spring)
        self.twins[1] = self.twins[0]
        with t.random.fork_rng(devices=[]):
            self.rule = Rule()
        self.rule.load_state_dict(
            t.load(f"runs/meta_motion_{seed}.pt", map_location="cpu", weights_only=True)
        )
        self.weight = t.zeros(2, n, 17)
        self.audit = []

    def predict(self, control, h, hist):
        self.view = h.view(6, self.n, 17)[self.lanes]
        self.history = hist.view(6, self.n, 6)[self.lanes, :, :5]
        self.logit = control.scores(h, 2, hist[:, :5]).view(6, self.n)[self.lanes]

    def move(self, z):
        super().move(z)
        self.travel = z.reshape(6, self.n)[self.lanes]
        self.codebook[self.lanes] -= self.weight * self.travel.unsqueeze(-1)

    def learn(self, ok):
        labels = t.as_tensor(ok, dtype=t.float32)[self.lanes]
        loss = nn.functional.binary_cross_entropy_with_logits(
            self.logit, labels, reduction="none"
        )
        labels[1] = labels[1].roll(1)
        self.weight = self.rule(
            self.weight, self.view, self.history, self.travel, self.logit, labels
        )
        self.audit.append(
            [loss.mean(1).tolist(), self.weight.norm(dim=-1).mean(1).tolist()]
        )


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)
