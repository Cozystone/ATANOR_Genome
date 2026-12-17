import sys
import torch as t
from torch import nn


class ResponseNet(nn.Module):
    def __init__(self, expanded=False):
        super().__init__()
        self.cell = nn.GRU(2, 16, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 1), nn.Softplus()
        )
        rng = t.get_rng_state()
        self.encoder = nn.Identity()
        if expanded:
            self.encoder = nn.Sequential(nn.Linear(2, 16), nn.SiLU())
            self.cell = nn.GRU(16, 16, batch_first=True)
        t.set_rng_state(rng)

    def advance(self, events, state=None):
        return self.cell(self.encoder(events), state)

    def measure(self, state, u):
        return u * self.head(t.cat([state, u], -1))


def train(seed):
    t.manual_seed(140000 + seed)
    expanded = "--expanded" in sys.argv
    name = "encoded" if expanded else "nonlinear"
    model = ResponseNet(expanded).cuda()
    opt = t.optim.Adam(model.parameters())
    for i in range(4000):
        u = t.rand(256, 48, 1, device="cuda") * 0.52
        c = t.rand_like(u) * 2 - 0.5
        change = t.rand_like(u) < (1 / 16)
        for j in range(1, 48):
            c[:, j] = t.where(change[:, j], c[:, j], c[:, j - 1])
        gain = t.tensor([0.40346746, 0.60520118], device="cuda")[
            t.randint(2, (256, 1, 1), device="cuda")
        ]
        z = gain * u * (1 + c) / (1 + c * u / 0.52)
        hist = model.advance(t.cat([u, z], 2))[0]
        p = model.measure(nn.functional.pad(hist[:, :-1], (0, 0, 1, 0)), u)
        loss = (p - z).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0:
            print(seed, i, loss.item(), flush=True)
    t.save(model.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)
