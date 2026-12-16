"""A point, a fixed unknown sensor and five interventions. No state labels in training."""
import torch as t


class World:
    def __init__(self, seed=61001):
        g = t.Generator().manual_seed(seed)
        q = t.linalg.qr(t.randn(3, 3, generator=g)).Q
        r = t.tensor([[[0,1,0],[-1,0,0],[0,0,1]],
                      [[1,0,0],[0,0,1],[0,-1,0]]], dtype=t.float)
        self.ops = q @ t.cat([r, r.mT, t.diag(t.tensor([1., 1., 0.]))[None]]) @ q.T
        self.camera = t.nn.functional.normalize(t.randn(3, 12, generator=g), dim=0)

    def sample(self, seed, n, steps, mode):
        g = t.Generator().manual_seed(seed)
        p = t.nn.functional.normalize(t.randn(n, 3, generator=g))
        a = t.randint(4, (steps, n), generator=g)
        if mode == "mixed":
            a[t.randint(steps, (n,), generator=g), t.arange(n)] = 4
        elif mode == "repeat":
            a.fill_(4)
        elif mode != "rotate":
            raise ValueError(mode)
        return p @ self.camera, a, self.roll(p, a)

    def roll(self, p, a):
        for i in a:
            p = (p[:, None] @ self.ops[i]).squeeze(1)
        return p @ self.camera


def metric(y, z):
    return {"accuracy": (t.cosine_similarity(y, z) > 3**0.5 / 2).float().mean().item(),
            "mse": (y-z).square().mean().item()}


if __name__ == "__main__":
    world = World()
    for mode in ("rotate", "mixed", "repeat"):
        x, a, z = world.sample(61002, 2048, 40, mode)
        oracle = world.roll(x @ t.linalg.pinv(world.camera), a)
        print(mode, "copy", metric(x, z), "oracle", metric(oracle, z))
