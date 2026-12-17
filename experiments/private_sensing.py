"""Closed-loop motor learning through delayed sensory prediction."""

import torch as t
from torch import nn
import json, sys


def world(n, s):
    body = t.randn(n // 2, 3).sign().repeat(2, 1)
    initial = body + s * t.randn(n, 3)
    noise = s * t.randn(n, 2)
    return body, initial, noise


def sense(body, a, noise):
    return (body * a).sum(1) + noise


def preflight(s):
    b, x, e = world(8192, s)
    for mode in ["fixed", "posterior"]:
        z = x.clone()
        for i in range(2):
            j = z.abs().argmin(1) if mode == "posterior" else t.full((len(x),), i)
            a = t.eye(3)[j]
            z += a * sense(b, a, e[:, i])[:, None]
        print(s, mode, ((z / s**2).tanh() - b).square().mean().item())


def mlp(d, out):
    return nn.Sequential(
        nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, out)
    )


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = mlp(1, 8)
        self.read = nn.Linear(8, 1)
        self.motor = mlp(1, 1)
        self.update = mlp(11, 8)

    def predict(self, h):
        return self.read(h).squeeze(-1)

    def move(self, p):
        return nn.functional.normalize(self.motor(p[..., None]).squeeze(-1), dim=1)

    def observe(self, h, p, a, y):
        innovation = y - (a * p).sum(1)
        return h + self.update(
            t.cat(
                [
                    h,
                    a[..., None],
                    y[:, None, None].expand_as(h[:, :, :1]),
                    innovation[:, None, None].expand_as(h[:, :, :1]),
                ],
                2,
            )
        )


def life(net, w, mode="own", donor=None):
    b, x, e = w
    h = net.encode(x[..., None])
    preds = [net.predict(h)]
    actions = []
    for i in range(2):
        p = preds[-1]
        q = p
        if mode == "same":
            q = donor[i].roll(len(b) // 2, 0)
        if mode == "exchange":
            q = donor[i].roll(1, 0)
        if mode == "reverse":
            q = -p
        if mode == "magnitude":
            q = p.sign() * p.abs().roll(1, 1)
        if mode == "second" and i == 1:
            q = donor[i].roll(len(b) // 2, 0)
        if mode == "blind":
            q = t.zeros_like(p)
        if mode == "stale":
            q = preds[0]
        a = net.move(q)
        if mode == "fixed":
            a = t.eye(3)[i].expand_as(p)
        if mode == "random":
            a = nn.functional.normalize(t.randn_like(p), dim=1)
        y = sense(b, a, e[:, i])
        h = net.observe(h, p, a, y)
        preds.append(net.predict(h))
        actions.append(a)
    return preds, actions


if __name__ == "__main__" and "check" in sys.argv:
    t.manual_seed(200)
    for s in [0.75, 0.95]:
        preflight(s)


@t.no_grad()
def assess(net, s):
    t.manual_seed(47511)
    w = world(8192, s)
    b = w[0]
    donor, _ = life(net, w)
    out = {}
    for mode in [
        "own",
        "same",
        "exchange",
        "stale",
        "random",
        "blind",
        "reverse",
        "magnitude",
        "second",
        "fixed",
    ]:
        ps, acts = life(net, w, mode, donor)
        errors = [(p - b).square().mean(1) for p in ps]
        last = errors[-1]
        if mode == "own":
            ref = last
        # cluster duplicate bodies, including neighbouring donor dependency in blocks
        delta = (last - ref).reshape(2, 64, -1).mean((0, 2))
        out[mode] = dict(
            mse=[v.mean().item() for v in errors],
            sign=(ps[-1].sign() == b).float().mean().item(),
            lower=(delta.mean() - 2 * delta.std() / 8).item(),
            gain=(1 - ref.mean() / last.mean()).item(),
            energy_on_least_confident=[
                a.square().gather(1, p.abs().argmin(1, keepdim=True)).mean().item()
                for a, p in zip(acts, ps)
            ],
        )
    return out


def train(seed):
    t.manual_seed(seed)
    net = Agent()
    opt = t.optim.Adam(net.parameters(), capturable=True)

    def step():
        opt.zero_grad(set_to_none=True)
        w = world(512, 0.75)
        ps, _ = life(net, w)
        target = w[0] + 0.75 * t.randn_like(w[0])
        loss = sum((p - target).square().mean() for p in ps)
        loss.backward()
        opt.step()

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(5):
            step()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        step()
    for _ in range(5994):
        graph.replay()
    return net


if __name__ == "__main__" and "run" in sys.argv:
    t.set_default_device("cuda")
    for seed in (1, 2, 3):
        net = train(seed)
        results = {s: assess(net, s) for s in (0.75, 0.95)}
        with open(f"results/private_sensing/audit{seed}.json", "w") as f:
            json.dump(results, f, indent=2)
        print(
            seed,
            [
                (s, [round(v["gain"], 3) for v in r.values()])
                for s, r in results.items()
            ],
            flush=True,
        )
