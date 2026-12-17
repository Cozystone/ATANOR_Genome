"""Continuous slow updates across three sensor distributions."""

from .visual_mixture import (
    Products,
    Strip,
    Remap,
    sources,
    sample,
    mix,
    sights,
    checkpoint,
)
import numpy as np
import torch as t
from pathlib import Path
import json


def transform(d, v, stage):
    return (v, v / 2, (v + d) / 2**0.5, (v - d) / 2**0.5)[stage]


def reconstruct(remap, endpoint, pred):
    for step in (2, 1, 0):
        endpoint = remap(endpoint, pred[step::3])
    return endpoint


def train(seed, order_test=False, consolidate=False, horizon=False, motor=False):
    if horizon and (not order_test or consolidate):
        raise ValueError("horizon requires order-test without consolidation")
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    eye.cuda().requires_grad_(False)
    remap.cuda().requires_grad_(False)
    rule = Products(2).cuda()
    rule.load_state_dict(t.load(checkpoint(seed, True, True), weights_only=True))
    opt = t.optim.Adam(rule.parameters())
    src = sources("cuda")
    if motor:
        assert order_test and not consolidate and not horizon
        from .motor_consistency import contexts, scores, divergence
        from .picture_touch import Touch

        head = Touch().heads[0]
        head.load_state_dict(
            {
                k[len("heads.0.") :]: v
                for k, v in state.items()
                if k.startswith("heads.0.")
            }
        )
        head.cuda().requires_grad_(False)
        ctx = contexts(src)

    def batch(stage):
        d, v = sample(*src, (2, 12, 32, 1))
        v = transform(d, v, stage)
        angle = t.randint(8, (32, 1), device="cuda") * (t.pi / 4)
        sensors = mix(d, v, angle)
        travel = d + v * (4 * t.rand(32, 1, device="cuda") - 2)
        if horizon:
            with t.random.fork_rng(devices=[0]):
                total = travel.reshape(4, 3, 32, 1).sum(1).repeat_interleave(3, 0)
                start, end = sights(eye, total, False)
        before, after = sights(eye, travel, False)
        if horizon and not t.equal(start, before):
            raise RuntimeError("unmatched first frames")
        stats = t.zeros(32, rule.width, device="cuda")
        pred = []
        for x, y, z in zip(before, after, sensors):
            pred.append((rule.slope(stats) * z).sum(-1, keepdim=True))
            stats = rule(stats, x, y, z)
        if horizon:
            return (
                (reconstruct(remap, end[::3], t.stack(pred)) - before[::3])
                .square()
                .mean()
            )
        reconstructed = remap(after, t.stack(pred))
        loss = (reconstructed - before).square().mean()
        if motor:
            loss = loss + divergence(
                scores(head, ctx, reconstructed), scores(head, ctx, before)
            )
        return loss

    t.manual_seed(404000 + seed)
    if order_test:
        from copy import deepcopy

        starts = {}
        for name, stages in (("forward", (1, 2, 3)), ("reverse", (3, 2, 1))):
            rule.load_state_dict(
                t.load(checkpoint(seed, True, True), weights_only=True)
            )
            opt = t.optim.Adam(rule.parameters())
            avg = deepcopy(rule).requires_grad_(False)
            if consolidate:
                from .consolidate_mix import Consolidator

                learner = Consolidator(rule)
            count = 0
            for stage in stages:
                if name == "forward":
                    starts[stage] = t.cuda.get_rng_state()
                else:
                    t.cuda.set_rng_state(starts[stage])
                for _ in range(1000):
                    opt.zero_grad()
                    batch(stage).backward()
                    opt.step()
                    if consolidate:
                        learner.step(rule)
                    count += 1
                    if not (horizon or motor):
                        for a, b in zip(avg.parameters(), rule.parameters()):
                            a.lerp_(b.detach(), 1 / count)
                if name == "forward" and not (horizon or motor):
                    ref = t.load(f"runs/shift_{stage}_{seed}.pt", weights_only=True)
                    for k, v in rule.state_dict().items():
                        t.testing.assert_close(v, ref[k], rtol=0, atol=0)
                print(seed, name, stage, flush=True)
            if motor:
                t.save(rule.state_dict(), f"runs/order_{name}_motor_{seed}.pt")
                continue
            if horizon:
                t.save(rule.state_dict(), f"runs/order_{name}_three_{seed}.pt")
                continue
            for tag, m in (("raw", rule), ("avg", avg)):
                path = f"runs/order_{name}_{tag}_{seed}.pt"
                if consolidate:
                    ref = t.load(path, weights_only=True)
                    for k, v in m.state_dict().items():
                        t.testing.assert_close(v, ref[k], rtol=0, atol=0)
                else:
                    t.save(m.state_dict(), path)
            if consolidate:
                assert t.isfinite(learner.mean).all()
                t.nn.utils.vector_to_parameters(learner.mean, avg.parameters())
                t.save(avg.state_dict(), f"runs/order_{name}_learned_{seed}.pt")
                print(name, seed, learner.theta.tolist(), flush=True)
        return
    rows = []
    for stage in range(4):
        if stage:
            for _ in range(1000):
                opt.zero_grad()
                batch(stage).backward()
                opt.step()
            t.save(rule.state_dict(), f"runs/shift_{stage}_{seed}.pt")
        with t.no_grad(), t.random.fork_rng(devices=[0]):
            row = []
            for task in range(4):
                t.cuda.default_generators[0].manual_seed(405000 + seed)
                row.append(t.stack([batch(task) for _ in range(32)]).mean().item())
            print(seed, stage, row, flush=True)
            rows.append(row)
    path = Path("results/shifts")
    path.mkdir(exist_ok=True)
    (path / f"loss_{seed}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    import sys

    train(
        int(sys.argv[1]),
        "--order-test" in sys.argv,
        "--consolidate" in sys.argv,
        "--three" in sys.argv,
        "--motor-consistency" in sys.argv,
    )
