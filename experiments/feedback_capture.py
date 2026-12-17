"""Synthetic experience with the frozen predictor selecting each subsequent action."""

import copy, sys
import torch as t
from torch import nn
from .consequence import Consequence, paths, sample, outcome, whole, CENTRES


@t.no_grad()
def choose(m, p, x, pos, s, light, gains):
    n, l = s.shape
    h = s.new_zeros(1, n, 16)
    z = (x @ m.focus.T).transpose(-2, -1)
    acts = []
    for j in range(l):
        visual = z[:, j]
        scores = m.predict(
            h[0, :, None].expand(-1, 33, -1), visual, s[:, j, None].expand(-1, 33)
        )
        a = scores[..., 0].argmax(1)
        acts.append(a)
        d = outcome(
            p,
            x[:, j : j + 1],
            pos[:, j : j + 1],
            a[:, None],
            s[:, j : j + 1],
            light[:, j : j + 1],
            gains[:, j : j + 1],
        )[3]
        selected = visual.gather(1, a[:, None, None].expand(-1, 1, 2))
        obs = m.trace(selected, a[:, None], s[:, j : j + 1], d, light[:, j : j + 1])
        _, h = m.cell(obs, h)
    return t.stack(acts, 1)


def train(seed):
    m = Consequence(seed)
    m.interactions()
    m.load_state_dict(t.load(f"runs/contact_cross_{seed}.pt", weights_only=True))
    m.cuda()
    nets = [copy.deepcopy(m) for _ in range(2)]
    for net in nets:
        net.cell.flatten_parameters()
    opts = [t.optim.Adam(net.parameters(), capturable=True) for net in nets]
    p = paths().cuda()
    centres = t.tensor(CENTRES, dtype=t.float32, device="cuda")
    t.manual_seed(523000 + seed)
    from .collect import collect

    def update():
        x, pos, s, light, gains = sample(p, centres, True)
        after = nn.functional.pad(light[:, 1:], (0, 1), value=1.0)
        a = choose(m, p, x, pos, s, after, gains)
        b = collect(m, x, s)
        for net, opt, act in zip(nets, opts, (a, b)):
            d = outcome(p, x, pos, act, s, light, gains)[3]
            z = net.sense(x, act)
            out, _ = net.cell(net.trace(z, act, s, d, after))
            pred = net.predict(nn.functional.pad(out[:, :-1], (0, 0, 1, 0)), z, s)[
                ..., 0
            ]
            loss = (pred - (whole(s + d) - whole(s))).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return loss

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(5):
            update()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss = update()
    for i in range(5, 4000):
        graph.replay()
        if (i + 1) % 500 == 0:
            print(seed, i + 1, loss.item(), flush=True)
    for name, net in zip(("feedback_capture", "neutral_capture"), nets):
        t.save(net.cpu().state_dict(), f"runs/{name}_{seed}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
