"""Two prediction objectives on matched moving sensory streams."""

import sys
from copy import deepcopy
import numpy as np
import torch as t
from torch import nn
from .terminal import Conditioned, P, F
from .visual_timing import Timed, Gates, events, frames, second_pair
from .visual_remap import Remap
from .rigid_family import family


def roll(gates, remap, x, y, extra, d):
    read, write = gates(x, y, extra)
    state = t.zeros_like(x[0, 0])
    out = []
    for a, b, r, w, step in zip(x[0], x[1], read, write, d):
        out.append(t.lerp(a, state, r))
        state = t.lerp(state, b, w)
        for displacement in step.split(1, 1):
            state = remap(state, -displacement)
    return t.stack(out)


@t.no_grad()
def scene(rng, basis, brain, n=32, length=12):
    preview, hidden = events(rng, length, n)
    mask = t.tensor(np.stack([~hidden, preview]), device="cuda")
    u = t.stack(
        [
            t.tensor(a, device="cuda", dtype=t.float32)[
                t.randint(len(a), (length, n), device="cuda")
            ]
            for a in (P, P, F)
        ],
        2,
    )
    c = t.rand(1, n, 1, device="cuda") * 2 - 0.5
    sign = t.randint(2, (1, n, 1), device="cuda") * 2 - 1
    raw = u * sign * (1 + c) / (1 + c * u.abs() / float(P[-1]))
    pos = (raw[:, :, :, None] * basis[t.randint(len(basis), (n,), device="cuda")]).sum(
        2
    )
    d = t.diff(pos, dim=-1, prepend=t.zeros_like(pos[:, :, :1]))
    trajectory = t.stack([u, d], -1).flatten(2)
    origin = pos[:, :, 2].cumsum(0) - pos[:, :, 2]
    f = nn.functional.normalize(t.randn(2, length, n, 16, device="cuda"), dim=-1)
    g = t.rand(2, length, n, device="cuda") * 2 - 1
    idx = np.maximum.accumulate(
        np.where(preview, np.arange(length)[:, None], 0), axis=0
    )
    where = (idx, np.arange(n))
    target = t.where(mask[0], g[0], (g[1] + origin)[where] - origin)
    identity = t.where(mask[0, :, :, None], f[0], f[1][where])

    def render(tex, loc):
        img = frames(tex.reshape(-1, 16), loc.flatten(), False)
        return brain.eye(nn.functional.avg_pool2d(img, 8)).reshape(*loc.shape, 17)

    x = render(f, g)
    pair = render(f, g)
    y = t.where(mask[..., None], pair, pair.roll(1, 2))
    extra = second_pair(brain.eye, f.reshape(-1, 16), g.flatten(), mask, False)
    reveal = render(identity, target)
    event = (2 * ((target - pos[:, :, 2]) / 2).sin().abs() <= 0.21).float()
    state = t.zeros(n, 16, device="cuda")
    history = []
    for row in trajectory:
        history.append(state)
        state = brain.cell(row, state)
    brain.context = t.stack(history).flatten(0, 1)
    return x, y, extra, d, trajectory[:, :, :5].flatten(0, 1), event.flatten(), reveal


def losses(gates, remap, brain, batch):
    x, y, extra, d, hist, event, reveal = batch
    pred = roll(gates, remap, x, y, extra, d)
    score = brain.scores(pred.flatten(0, 1), 2, hist)
    return (
        nn.functional.binary_cross_entropy_with_logits(score, event),
        (pred - reveal).square().mean(),
    )


def consistency(model, teacher, x, d):
    state = x
    for step in d.split(1, -1):
        state = model(state, -step.expand(*x.shape[:-1], 1))
    with t.no_grad():
        reference = teacher(x, -d.sum(-1, keepdim=True).expand(*x.shape[:-1], 1))
    return (state - reference).square().mean()


def train(seed, check=False, joint=False, composed=False):
    if composed and not joint:
        raise ValueError("composed requires joint")
    prefix = "composed" if composed else "joint"
    t.manual_seed(395000 + seed)
    rng = np.random.default_rng(395000 + seed)
    brain = Conditioned(seed, "direct", "causal_")
    brain.enable()
    brain.load_state_dict(t.load(f"runs/seq_varied_{seed}.pt", weights_only=True))
    brain.cuda().requires_grad_(False)
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    remap.cuda().requires_grad_(False)
    teacher = deepcopy(remap)
    old = Gates()
    old.load_state_dict(t.load(f"runs/four_{seed}.pt", weights_only=True))
    old.cuda()
    models = nn.ModuleList([deepcopy(old), deepcopy(old)])
    basis = t.tensor(np.array(list(family())), device="cuda", dtype=t.float32).reshape(
        -1, 3, 14
    )[:, :, [2, 5, 13]]
    if joint:
        models = nn.ModuleList([models[0]])
        remap.requires_grad_(True)
        files = [
            (models[0], f"runs/{prefix}_gate_{seed}.pt"),
            (remap, f"runs/{prefix}_motion_{seed}.pt"),
        ]
    else:
        files = [
            (m, f"runs/contact_timing_{j}_{seed}.pt") for j, m in enumerate(models)
        ]
    if check:
        for module, path in files:
            module.load_state_dict(t.load(path, weights_only=True))
    else:
        opt = t.optim.Adam(
            [param for module, _ in files for param in module.parameters()]
        )
        for i in range(1000):
            batch = scene(rng, basis, brain)
            loss = sum(losses(m, remap, brain, batch)[j] for j, m in enumerate(models))
            if composed:
                loss = loss + consistency(remap, teacher, batch[0], batch[3])
            opt.zero_grad()
            loss.backward()
            opt.step()
    if check or joint:
        t.manual_seed(396000 + seed)
        rng = np.random.default_rng(396000 + seed)
    with t.no_grad():
        metrics = []
        errors = []
        for _ in range(64):
            batch = scene(rng, basis, brain)
            errors.append(
                t.stack(
                    [
                        consistency(m, teacher, batch[0], batch[3])
                        for m in (teacher, remap)
                    ]
                )
            )
            metrics.append(
                t.stack(
                    [
                        t.stack(losses(m, remap, brain, batch))
                        for m in (models if joint else (old, *models))
                    ]
                )
            )
        print(seed, "composition", t.stack(errors).mean(0).tolist())
        print(seed, "held", t.stack(metrics).mean(0).tolist(), flush=True)
    if not check:
        for module, path in files:
            t.save(module.cpu().state_dict(), path)


class ContactTiming(Timed):
    def __init__(self, seed, code, n, spring):
        super().__init__(seed, code, n, spring, True)
        self.twins = [deepcopy(self.gates), deepcopy(self.gates)]
        for j, model in enumerate(self.twins):
            model.load_state_dict(
                t.load(f"runs/contact_timing_{j}_{seed}.pt", weights_only=True)
            )

    def sense(self, i, start, eye, h, g, f):
        origin, preview, seed, texture, offset, x, y, stable = self.scene(
            i, start, eye, h, g, f
        )
        with t.random.fork_rng(devices=[0]):
            t.cuda.default_generators[0].manual_seed(seed + 800)
            extra = second_pair(
                eye,
                t.cat([f, texture]).cuda(),
                t.tensor(np.r_[g, offset], device="cuda"),
                stable,
                True,
            )
        motor = h.view(6, self.n, 17)
        audit = []
        for lane, model in enumerate((self.gates, *self.twins, None, self.twins[0])):
            model = getattr(self, "uniform_gate", model)
            if model is None:
                self.codebook[lane, preview] = x[1, preview]
                motor[lane, self.hidden] = self.codebook[lane, self.hidden]
                continue
            r, w = model(x, y, extra)
            if lane == 1 and hasattr(self, "trace_read"):
                self.trace_read(x, r, w)
            motor[lane] = t.lerp(x[0], self.codebook[lane], r)
            source = (
                x[1].roll(2, 0)
                if lane == 4 and not getattr(self, "cross", False)
                else x[1]
            )
            self.codebook[lane] = t.lerp(self.codebook[lane], source, w)
            if lane < 3:
                audit.append(
                    [
                        [int(mask.sum()), float(gate[mask].sum())]
                        for gate, mask in (
                            (r, self.hidden),
                            (r, ~self.hidden),
                            (w, preview),
                            (w, ~preview),
                        )
                    ]
                )
        self.diagnostics.append(audit)
        goals = np.tile(g, (6, 1))
        goals[:5, self.hidden] = (self.goal - origin)[:5, self.hidden]
        return goals.flatten()

    def move(self, z):
        self.codebook[:5] = self.single(self.codebook[:5], -z.reshape(6, self.n, 1)[:5])


class JointTiming(ContactTiming):
    def __init__(self, seed, code, n, spring, composed=False):
        super().__init__(seed, code, n, spring)
        prefix = "composed" if composed else "joint"
        self.twins.reverse()
        self.twins[0].load_state_dict(
            t.load(f"runs/{prefix}_gate_{seed}.pt", weights_only=True)
        )
        self.motion = deepcopy(self.single)
        self.motion.load_state_dict(
            t.load(f"runs/{prefix}_motion_{seed}.pt", weights_only=True)
        )

    def move(self, z):
        # Preserve original batch shape and arithmetic for the control lanes.
        changed = [2, 4] if getattr(self, "cross", False) else [1, 4]
        moved = self.motion(self.codebook[changed], -z.reshape(6, self.n, 1)[changed])
        super().move(z)
        self.codebook[changed] = moved


if __name__ == "__main__":
    for seed in (1, 2):
        train(
            seed, "--check" in sys.argv, "--joint" in sys.argv, "--composed" in sys.argv
        )
