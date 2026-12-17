"""Batched closed-loop MuJoCo. Each action receives only realized past motion."""

import sys, json
import numpy as np
import torch as t
from mujoco import rollout
import mujoco as mj
from .feedback import (
    evaluate,
    Physical,
    restore_all,
    step,
    impulses,
    previous,
    grid,
    scene,
    world,
    P,
    F,
    pick,
    LIVE,
    LENGTHS,
    hit,
)


class Batch:
    def __init__(self, b, s, gravity):
        self.s = s
        self.m = world(b)
        self.m.opt.gravity[0] = gravity
        self.data = mj.MjData(self.m)
        self.state = np.zeros((len(s), 3))

    def move(self, a, j):
        ctrl = np.repeat((self.s * a)[:, None, None], LENGTHS[j], axis=1)
        path, _ = rollout.rollout(self.m, self.data, self.state, ctrl)
        self.state = path[:, -1].copy()
        return self.state[:, 1].copy()


@t.no_grad()
def closed(models, net, b, g, s, state, gravity=0, sim=None, carry=False):
    n, head, _ = models
    if sim is None:
        sim = Batch(b, s, gravity)
    x = scene(g)
    h = n.core(x[:, :1])[1][0]
    a = t.tensor(P).float().expand(len(g), -1)
    zero = t.zeros(len(g), 1)
    u = P[net(h, state, zero, zero, a, first=True).argmax(1).numpy()]
    z = t.tensor(sim.move(u, 0)).float()[:, None]
    v = P[net(h, state, t.tensor(u).float()[:, None], z, a).argmax(1).numpy()]
    mid = sim.move(v, 1)
    x[:, 1, 17] = t.tensor((u + 2 * v) / 3)
    x[:, 1, 18] = t.tensor(mid)
    w = pick(head, n.core(x[:, :2])[1][0], x)
    x[:, 2, 17] = t.tensor(w)
    late = sim.move(w, 2)
    x[:, 2, 18] = t.tensor(late - mid)
    f = F[n(x, t.tensor(F).float().expand(len(g), -1))[0].argmax(1).numpy()]
    end = sim.move(f, 3)
    result = (hit(g, end), np.stack([u, v, w, f], 1))
    if carry:
        from .continuity import advance

        final = t.tensor(np.stack([f, end - late], 1)).float()[:, None]
        events = t.cat([x[:, 1:, 17:], final], 1)
        return (*result, advance(models[2], state, events))
    return result


def load_net(seed, order, prefix):
    net = Physical("trace" in prefix, "masked" in prefix)
    weights, net.motor.fast, net.motor.gram = t.load(
        LIVE.parent / f"{prefix}_{seed}_{order}.pt", weights_only=True
    )
    net.load_state_dict(weights)
    return net


def audit(seed, order, prefix):
    models = restore_all(seed, order)
    net = load_net(seed, order, prefix)
    for b, old in enumerate(grid()):
        rng = np.random.default_rng(281000 + b)
        prev, g = [np.tile(rng.uniform(-1, 1, 512), 4) for _ in range(2)]
        past = np.tile(np.repeat([-1, 1], 512), 2)
        s = past.copy()
        s[1024:] *= -1
        state = previous(models, prev, past, old)
        fast, quick, *_ = step(models, net, g, s, impulses(b), state)
        for gravity in (0, 5):
            ok, c = closed(models, net, b, g, s, state, gravity)
            if not gravity:
                assert np.array_equal(quick, c) and np.array_equal(fast, ok)
            assert np.array_equal(c[:1024, 0], c[1024:, 0])
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        order=order,
                        body=b,
                        gravity=gravity,
                        full=ok.mean(),
                        stable=ok[:1024].mean(),
                        surprise=ok[1024:].mean(),
                        surprise_far=ok[(s != past) & (abs(g) > 0.55)].mean(),
                    )
                ),
                flush=True,
            )


def fresh(seed, order, prefix):
    models = restore_all(seed, order)
    net = load_net(seed, order, prefix)
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                bodies=[
                    evaluate(models, net, b, impulses(b), q, offset=281000)
                    for b, q in enumerate(grid())
                ],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for seed in range(1, 7):
        for order in range(2):
            (fresh if "--fresh" in sys.argv else audit)(seed, order, sys.argv[1])
