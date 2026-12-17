"""Independent per-life motion learning from the executed final command."""

import torch as t
from .contact_timing import ContactTiming


class Online(ContactTiming):
    cross = True
    lanes = [1, 4]

    def __init__(self, seed, code, n, spring):
        super().__init__(seed, code, n, spring)
        self.twins[1] = self.twins[0]
        self.single.requires_grad_(False)
        self.delta = t.nn.Parameter(t.zeros(2, n, *self.single.net[-1].weight.shape))
        self.opt = t.optim.Adam([self.delta])
        self.state = self.codebook[self.lanes].clone()
        self.errors = []
        self.audit = []

    @t.enable_grad()
    def trace_read(self, x, r, w):
        self.read = t.lerp(x[0], self.state, r)
        self.state = t.lerp(self.state, x[1], w)

    def move(self, z):
        super().move(z)
        d = -z.reshape(6, self.n, 1)[self.lanes]
        with t.enable_grad():
            feat = self.single.net[:-1](t.cat([self.state, d], -1))
            plastic = feat
            if self.relative:
                plastic = feat - self.single.net[:-1](
                    t.cat([self.state, t.zeros_like(d)], -1)
                )
            change = (self.delta @ plastic.unsqueeze(-1)).squeeze(-1)
            # Match batched baseline exactly in forward; carry its gradient.
            raw = self.state + self.single.net[-1](feat)
            self.state = self.codebook[self.lanes] + (raw - raw.detach()) + change
        self.codebook[self.lanes] = self.state.detach()

    @t.enable_grad()
    def predict(self, control, h, hist):
        inputs = h.clone().view(6, self.n, -1)
        t.testing.assert_close(inputs[self.lanes], self.read.detach())
        inputs[self.lanes] = self.read
        self.logit = control.scores(inputs.flatten(0, 1), 2, hist[:, :5]).reshape(
            6, self.n
        )[self.lanes]

    @t.enable_grad()
    def learn(self, ok):
        labels = t.as_tensor(ok, dtype=t.float32)[self.lanes]
        labels[1] = labels[1].roll(1)
        loss = t.nn.functional.binary_cross_entropy_with_logits(
            self.logit, labels, reduction="none"
        )
        self.errors.append(loss)
        if len(self.errors) == 12:
            score = t.stack(self.errors).mean(0)
            self.opt.zero_grad()
            self.delta.grad = t.autograd.grad(score.sum(), self.delta)[0]
            self.opt.step()
            self.audit.append(
                [
                    score.detach().mean(1).tolist(),
                    self.delta.detach().flatten(2).norm(dim=-1).mean(1).tolist(),
                ]
            )
            self.state = self.state.detach()
            self.errors.clear()
