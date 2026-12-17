"""Predict terminal contact from a continuous stream of own commands and movements."""

import torch as t
from torch import nn
from .self_motion import Strip, grid, scene, net, command, remaining
from .ongoing import mechanics


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(6, 16, batch_first=True)
        self.first = net(16)
        self.final = net(16 + 17 + 4)

    def context(self, observations):
        out, _ = self.cell(observations[:, :-1])
        return nn.functional.pad(out, (0, 0, 1, 0))


def vision(seed):
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    return eye.cuda().requires_grad_(False)


def signals(u, early, c, response):
    return t.cat([u, early / 0.13, c / 0.26, response / 0.26], -1)


def motions(matrix, u, v, sign, carry=False):
    forces = t.cat([0.13 * u * sign, remaining(u) * v * sign], -1)
    obs = forces @ matrix[:, 1:, :]
    # End velocity decays under a further 14 ticks of passive dynamics.
    k = t.arange(u.shape[1], device=u.device)
    lag = k[:, None] - k[None, :]
    alpha = matrix[:, 0:1, 6:7]
    weights = (lag > 0) * alpha.pow(
        (lag - 1).clamp_min(0) if carry else 2 * (lag - 1).clamp_min(0) + 1
    )
    return obs + (weights @ obs[:, :, 6:]) * matrix[:, :1, :]


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = net(17)
        self.final = net(38)

    def forward(self, x, last, initial):
        head = self.first if initial else self.final
        return last * head(t.cat([x, last], -1))


def train(seed, carry=False):
    t.manual_seed((478000 if carry else 475000) + seed)
    eye = vision(seed)
    model = Controller().cuda()
    learner = model
    if carry:
        model.load_state_dict(t.load(f"runs/volatility_{seed}.pt", weights_only=True))
        model.requires_grad_(False)
        learner = Correction().cuda()
    opt = t.optim.Adam(learner.parameters())
    q0 = grid().cuda()
    impulse = mechanics().cuda()
    n = l = 32

    def rand():
        return t.rand(n, l, 1, device="cuda")

    for phase in range(2):
        for step in range(2000):
            gear = t.randint(2, (n,), device="cuda")
            matrix = impulse[gear]
            q = q0[gear].repeat_interleave(l, 0)
            h, g, _, _ = scene(eye, q, False)
            regime = (
                (rand() < 1 / 32).long().cumsum(1)
                + t.randint(2, (n, 1, 1), device="cuda")
            ) % 2
            sign = (1 - 2 * (rand() < 0.5 * regime).float()).cumprod(1) * (
                t.randint(2, (n, 1, 1), device="cuda") * 2 - 1
            )
            u, v = t.randint(3, (2, n, l, 1), device="cuda").float() - 1
            obs = motions(matrix, u, v, sign, carry)
            last = nn.functional.pad(obs[:, :-1, 4:5] / 0.13, (0, 0, 1, 0))
            early = obs[:, :, :3]
            state = model.context(signals(u, early, remaining(u) * v, obs[:, :, 3:4]))
            y = t.cat([state, h.reshape(n, l, 17), u, early / 0.13], -1)
            if phase:
                with t.no_grad():
                    chosen = command(
                        model.final(y) + (learner(y, last, False) if carry else 0)
                    )
                    delta = (
                        obs[:, :, 5:6]
                        + (chosen - v) * sign * remaining(u) * matrix[:, 2:3, 5:6]
                    )
                pred = model.first(state.detach()) + (
                    learner(state, last, True) if carry else 0
                )
                act = u
            else:
                delta = obs[:, :, 5:6]
                pred = model.final(y) + (learner(y, last, False) if carry else 0)
                act = v
            touch = (2 * ((g.reshape(n, l, 1) - delta) / 2).sin().abs() <= 0.21).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred.gather(-1, act.long() + 1), touch
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(seed, phase, loss.item(), flush=True)
    tag = "volatility_carry" if carry else "volatility"
    t.save(learner.state_dict(), f"runs/{tag}_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        import sys

        train(seed, "--carry" in sys.argv)
