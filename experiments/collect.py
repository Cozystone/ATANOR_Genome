"""Paired self-collected exposures with a frozen neutral-context motor sampler."""

import copy, sys
import torch as t
from torch import nn
from .consequence import Consequence, paths, sample, outcome, whole, CENTRES


@t.no_grad()
def collect(m, retina, s):
    z = retina @ m.focus.T
    z = z.transpose(-2, -1)
    # Split the first affine layer to avoid allocating repeated zero contexts.
    first = m.head[0]
    x = nn.functional.linear(z, first.weight[:, 16:18], first.bias)
    x = x + s[..., None, None] * first.weight[:, 18]
    return m.head[1:](x)[..., 0].argmax(-1)


def train(seed):
    m = Consequence(seed)
    m.load_state_dict(t.load(f"runs/body_only_{seed}.pt", weights_only=True))
    m.cuda()
    nets = [copy.deepcopy(m) for _ in range(2)]
    opts = [t.optim.Adam(net.parameters()) for net in nets]
    p = paths().cuda()
    centres = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    t.manual_seed(522000 + seed)
    for i in range(4000):
        x, pos, s, light, gains = sample(p, centres, True)
        a = collect(m, x, s)
        for net, opt, act in zip(nets, opts, (a, a.roll(1, 0))):
            d = outcome(p, x, pos, act, s, light, gains)[3]
            z = net.sense(x, act)
            after = nn.functional.pad(light[:, 1:], (0, 1), value=1.0)
            out, _ = net.cell(net.trace(z, act, s, d, after))
            pred = net.predict(nn.functional.pad(out[:, :-1], (0, 0, 1, 0)), z, s)[
                ..., 0
            ]
            loss = (pred - (whole(s + d) - whole(s))).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if i % 500 == 0:
            print(seed, i, flush=True)
    for name, net in zip(("collected", "reassigned"), nets):
        t.save(net.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
