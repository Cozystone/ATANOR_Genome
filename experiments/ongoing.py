"""Learn a residual modulated by the most recent measured displacement."""

import torch as t
from torch import nn
import numpy as np
from .self_motion import Pool, Strip, grid, scene, remaining, command, blind, Rotor, net


def mechanics():
    rows = []
    for b in range(2):
        arm = Rotor(b, 3)
        arm.state[0, 2] = 1
        tr = []
        arm.advance(np.eye(3)[1], 3, tr)
        arm.advance(np.eye(3)[2], 11, tr)
        rows.append(
            np.column_stack(
                (tr[0], tr[1][:, :3].sum(1), tr[1][:, -1], arm.state[:, 1:])
            )
        )
    return t.tensor(np.stack(rows), dtype=t.float32)


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.base = Pool(d).requires_grad_(False)
        self.adjust = net(d + 1)

    def forward(self, x, last):
        return self.base(x) + last * self.adjust(t.cat([x, last], 1))


def load(seed, trained=True):
    first, second = Residual(21), Residual(25)
    first.base.load_state_dict(
        t.load(f"runs/late_motion_{seed}.pt", map_location="cpu", weights_only=True)[0]
    )
    second.base.load_state_dict(
        t.load(f"runs/late_trace_{seed}.pt", map_location="cpu", weights_only=True)
    )
    if trained:
        for m, w in zip(
            (first, second),
            t.load(f"runs/ongoing_{seed}.pt", map_location="cpu", weights_only=True),
        ):
            m.adjust.load_state_dict(w)
    return first, second


def train(seed):
    t.manual_seed(473000 + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    eye.cuda().requires_grad_(False)
    first, second = [m.cuda() for m in load(seed, False)]
    n = 512
    impulse = mechanics().cuda()
    q0 = grid().cuda()

    def draw(k):
        return t.randint(k, (n, 1), device="cuda")

    for phase, m in enumerate([second, first]):
        opt = t.optim.Adam(m.adjust.parameters())
        for step in range(2000):
            if step % 192 == 0:
                gear = draw(2).flatten()
                q = q0[gear]
                basis = impulse[gear]
                history = t.zeros(n, 4, device="cuda")
                last = speed = t.zeros(n, 1, device="cuda")
                sign = draw(2).float() * 2 - 1
            sign = sign * (1 - 2 * (draw(8) == 0).float())
            h, g, _, _ = scene(eye, q, False)
            x = t.cat([h, history], 1)
            u = draw(3).float() - 1
            forces = t.cat([speed, 0.13 * u * sign], 1)
            early = (forces[:, None] @ basis[:, :2, :3]).squeeze(1)
            y = t.cat([x, u, early / 0.13], 1)
            if phase:
                with t.no_grad():
                    v = command(second(y, last))
                pred = first(blind(x), last)
                act = u
            else:
                v = draw(3).float() - 1
                pred = second(y, last)
                act = v
            c = remaining(u) * v
            obs = (t.cat([forces, c * sign], 1)[:, None] @ basis).squeeze(1)
            history = t.cat([history[:, 2:], c / 0.26, obs[:, 3:4] / 0.26], 1)
            last, speed = obs[:, 4:5] / 0.13, obs[:, 6:]
            touch = (2 * ((g - obs[:, 5:6]) / 2).sin().abs() <= 0.21).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred.gather(1, act.long() + 1), touch
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(seed, phase, loss.item(), flush=True)
    t.save(
        (first.adjust.state_dict(), second.adjust.state_dict()),
        f"runs/ongoing_{seed}.pt",
    )


if __name__ == "__main__":
    for seed in [1, 2]:
        train(seed)
