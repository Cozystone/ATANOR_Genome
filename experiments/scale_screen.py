"""Paired retinal screen. No state changes between the four return probes."""

import sys
import torch as t
from .scale_eye import Fusion, frames, retina
from .motifs_test import Feedback
from .surface import stream


@t.no_grad()
def evaluate(cls, seed, n=64):
    nets = [Fusion(), Fusion()]
    for net, w in zip(nets, t.load(f"runs/scales_{seed}.pt", weights_only=True)):
        net.load_state_dict(w)
        net.cuda()
    t.manual_seed(893023 + seed)
    r = cls(n, 128, 128)
    r.attend = False
    boundary = None
    states = [Feedback(n) for _ in range(3)]
    hits = t.zeros(3, 3, dtype=t.long)
    for i, f, s, g in stream(850 + seed, n):
        if i == 32:
            if boundary is None:
                boundary = (r.cx, r.cy, r.prev)
            r.cx, r.cy, r.prev = boundary
        x = frames(f.cuda(), t.tensor(g, device="cuda"), True)
        z = r.look(x.permute(0, 2, 3, 1).expand(-1, -1, -1, 3) * 255)[:, :12:3]
        inputs = [nets[0](z), nets[1](z[:, -1:]), nets[0](z[:, -1:])]
        for j, h in enumerate(inputs):
            h = h.cpu()
            p = states[j].read(h)
            if i in (15, 31, 32):
                hits[(15, 31, 32).index(i), j] += int((p[:, 0].numpy() * s > 0).sum())
            if i < 32:
                states[j].update(h, p, t.stack([t.ones(n), t.tensor(s)], 1))
    print(seed, 4 * n, hits.tolist(), flush=True)


if __name__ == "__main__":
    cls = retina(sys.argv[1])
    for seed in (1, 2):
        evaluate(cls, seed)
