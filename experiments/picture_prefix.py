"""Diagnostic only: feasible completion after each chosen command."""

import torch as t
import numpy as np
from .picture_run import Touch, Shared, stream, frames, execute, hit, grid, P, F


@t.no_grad()
def test_prefixes():
    for name, cls in [("touch", Touch), ("shared", Shared)]:
        for seed in [1, 2]:
            m = cls()
            m.load_state_dict(t.load(f"runs/{name}_motor_{seed}.pt", weights_only=True))
            m.eye.cuda()
            for b, q in enumerate(grid()):
                bank = 7000 + 2 * seed + b
                t.manual_seed(490000 + bank)
                _, f, s, g = next(stream(bank + 500, 4096))
                h = m.eye(
                    t.nn.functional.avg_pool2d(
                        frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
                    )
                ).cpu()
                pos, c, x = execute(m, h, t.tensor(s * q[0, 2]).float()[:, None], q, s)
                far = abs(g) > 0.55
                options = np.stack(np.meshgrid(P, F), -1).reshape(-1, 2)
                one = s[:, None] * (c[:, :1] * q[0, -1] + options @ q[1:, -1])
                two = s[:, None] * ((c[:, :2] @ q[:2, -1])[:, None] + F * q[2, -1])
                print(
                    name,
                    seed,
                    b,
                    int(far.sum()),
                    *[
                        int(hit(g[:, None], z).any(1)[far].sum())
                        for z in (one, two, pos[:, None])
                    ],
                )


if __name__ == "__main__":
    test_prefixes()
