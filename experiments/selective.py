"""Independent first-look decisions. No test-batch ranking."""

import torch as t
from torch import nn
from .scale_eye import Fusion, frames
from .surface import stream
from .motifs_test import Feedback


def mlp(d):
    return nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, 1))


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mlp(3)
        self.gain = mlp(2)
        self.register_buffer("cut", t.zeros(()))

    def combine(self, x):
        return (self.weight(x).softmax(1) * x[:, :, :1]).sum(1)

    def score(self, first):
        return self.gain(first[:, :2])

    def choose(self, first):
        return self.score(first) > self.cut


def features(keys, memory, rms):
    x = keys.double()
    pred = (x * memory.weights[:, None]).sum(2) / rms.masked_fill(rms == 0, 1)
    uncertainty = (t.bmm(x, memory.inverse) * x).sum(2)
    similarity = (x * x.mean(1, keepdim=True)).sum(2)
    return t.stack([pred, uncertainty, similarity], 2).float()


def eye(seed):
    net = Fusion()
    net.load_state_dict(t.load(f"runs/scales_{seed}.pt", weights_only=True)[1])
    return net.cuda().requires_grad_(False)


def view(net, f, g, held):
    x = frames(f.cuda(), t.tensor(g, device="cuda"), held)
    return net(t.nn.functional.avg_pool2d(x, 8)).cpu()


def train(seed):
    t.manual_seed(480000 + seed)
    net = eye(seed)
    reader = Reader()
    mem = Feedback(64)
    data = []
    for i, f, s, g in stream(4400 + seed, 64):
        if i == 32:
            break
        keys = t.stack([view(net, f, g, False) for _ in range(3)], 1)
        z = t.tensor(s).float()[:, None]
        data.append((features(keys, mem, t.ones_like(z)), z))
        first = keys[:, 0]
        mem.update(first, mem.read(first), t.cat([t.ones_like(z), z], 1))
    x, y = [t.cat(v) for v in zip(*data)]
    opt = t.optim.Adam(reader.parameters())
    for _ in range(32):
        for idx in t.randperm(len(x)).split(128):
            a, b = x[idx], y[idx]
            loss = (reader.combine(a) - b).square()
            gain = (a[:, 0, :1] - b).square() - loss.detach()
            opt.zero_grad()
            (loss + (reader.score(a[:, 0]) - gain).square()).mean().backward()
            opt.step()
    reader.cut.copy_(reader.score(x[:, 0]).detach().median())
    t.save(reader.state_dict(), f"runs/reader_{seed}.pt")


if __name__ == "__main__":
    for i in (1, 2):
        train(i)
