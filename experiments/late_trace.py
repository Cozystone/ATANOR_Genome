"""Second command predictor exposed to startup drift without a speed label."""

import torch as t
import numpy as np
from .self_motion import Pool, Strip, grid, scene, histories, remaining, Rotor


def basis():
    rows = []
    for b in range(2):
        arm = Rotor(b, 3)
        arm.state[0, 2] = 1
        trace = []
        arm.advance(np.array([0.0, 1.0, 0.0]), 3, trace)
        arm.advance(np.array([0.0, 0.0, 1.0]), 11)
        rows.append(np.column_stack((trace[0], arm.state[:, 1])))
    return t.tensor(np.stack(rows), dtype=t.float32)


def train(seed):
    t.manual_seed(472000 + seed)
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    eye.cuda().requires_grad_(False)
    model = Pool(25).cuda()
    opt = t.optim.Adam(model.parameters())
    q0 = grid().cuda()
    response = basis().cuda()
    for _ in range(2000):

        def draw(n):
            return t.randint(n, (512, 1), device="cuda")

        gear = draw(2).flatten()
        q = q0[gear]
        h, g, s, _ = scene(eye, q, False)
        prev = histories(q, s)
        u, v = draw(3).float() - 1, draw(3).float() - 1
        drift = draw(2) * (4 * t.rand_like(s) - 2)
        forces = t.cat([drift, s * u * 0.13, s * v * remaining(u)], 1)
        obs = (forces[:, None] @ response[gear]).squeeze(1)
        touch = (2 * ((g - obs[:, 3:]) / 2).sin().abs() <= 0.21).float()
        pred = model(t.cat([h, prev, u, obs[:, :3] / 0.13], 1))
        loss = t.nn.functional.binary_cross_entropy_with_logits(
            pred.gather(1, v.long() + 1), touch
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(seed, loss.item(), flush=True)
    t.save(model.state_dict(), f"runs/late_trace_{seed}.pt")


if __name__ == "__main__":
    for seed in (1, 2):
        train(seed)


def sense_motion(arm, a, traced):
    trace = []
    displacement = arm.advance(a, 3, trace)
    return t.tensor(
        (trace[0] if traced else displacement[:, None]) / 0.13, dtype=t.float32
    )
