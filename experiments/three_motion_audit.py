"""Secondary check on fresh identical held trajectories; not a selection gate."""

from pathlib import Path
import json
import torch as t
from .shift_mix import (
    Strip,
    Remap,
    Products,
    mix,
    sample,
    sources,
    sights,
    transform,
    reconstruct,
)


@t.no_grad()
def audit(seed):
    eye = Strip()
    state = t.load(f"runs/seq_varied_{seed}.pt", weights_only=True)
    eye.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("eye.")})
    remap = Remap()
    remap.load_state_dict(t.load(f"runs/remap_{seed}.pt", weights_only=True))
    eye.cuda()
    remap.cuda()
    src = sources("cuda")
    models = {}
    for order in ("forward", "reverse"):
        for tag in ("raw", "three"):
            rule = Products(2).cuda()
            rule.load_state_dict(
                t.load(f"runs/order_{order}_{tag}_{seed}.pt", weights_only=True)
            )
            models[order + "_" + tag] = rule
    t.manual_seed(406000 + seed)
    scores = {key: [] for key in models}
    for stage in range(4):
        rows = {key: [] for key in models}
        for _ in range(32):
            d, v = sample(*src, (2, 12, 32, 1))
            v = transform(d, v, stage)
            angle = (t.randint(8, (32, 1), device="cuda") + 0.5) * (t.pi / 4)
            sensors = mix(d, v, angle)
            travel = d + v * (4 * t.rand(32, 1, device="cuda") - 2)
            with t.random.fork_rng(devices=[0]):
                first, end = sights(
                    eye,
                    travel.reshape(4, 3, 32, 1).sum(1).repeat_interleave(3, 0),
                    True,
                )
            before, after = sights(eye, travel, True)
            assert t.equal(first, before)
            for key, model in models.items():
                stats = t.zeros(32, model.width, device="cuda")
                predictions = []
                for x, y, z in zip(before, after, sensors):
                    predictions.append((model.slope(stats) * z).sum(-1, keepdim=True))
                    stats = model(stats, x, y, z)
                p = t.stack(predictions)
                rows[key].append(
                    t.stack(
                        [
                            (remap(after, p) - before).square().mean(),
                            (reconstruct(remap, end[::3], p) - before[::3])
                            .square()
                            .mean(),
                        ]
                    )
                )
        for key in models:
            scores[key].append(t.stack(rows[key]).mean(0).tolist())
    path = Path("results/three_motion")
    path.mkdir(exist_ok=True)
    (path / f"held_{seed}.json").write_text(json.dumps(scores, indent=2))
    for k, v in scores.items():
        print(seed, k, t.tensor(v).mean(0).tolist())


if __name__ == "__main__":
    for seed in (1, 2):
        audit(seed)
