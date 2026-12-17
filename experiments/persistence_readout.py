"""Score an endpoint change, not a hazard or time to first change."""

import json
from pathlib import Path
import torch as t
from .parallel_bodily import Temporal, paths, CENTRES, sample
from .sequential_evidence import Evidence


@t.no_grad()
def run(seed):
    m = Temporal(seed)
    curve = t.nn.Linear(16, 31)
    for mod, name in ((m, "persistence"), (curve, "curve")):
        mod.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    device = "cuda" if t.cuda.is_available() else "cpu"
    m.to(device)
    curve.to(device)
    actor = Evidence(m)
    p = paths().to(device)
    c = t.tensor(CENTRES, device=device).float()
    t.manual_seed(953000 + seed)
    start, end = t.triu_indices(32, 32, 1, device=device)
    batch = []
    for _ in range(64):
        x, a, s, _, light, _, _, d, labels = sample(
            p, c, 64, 32, True, True, actor=actor, persistence=True
        )
        z = m.sense(x, a)
        states, _ = m.cell(
            m.trace(z, a, s, d.gather(2, a[..., None]).squeeze(-1), light)
        )
        h = t.nn.functional.pad(states[:, :-1], (0, 0, 1, 0))
        estimate = curve(h)[:, start, end - start - 1].sigmoid()
        batch.append(t.stack([estimate, labels[:, start, end].float()]))
    pred, y = t.cat(batch, 1).reshape(2, 2, 2048, -1)
    metrics = {}
    for name, z in (
        ("forecast", pred),
        ("shuffled", pred.roll(1, 1)),
        ("time_only", y.flip(0).mean(1, True)),
    ):
        metrics[name] = (z - y).square().mean((1, 2)).tolist()
    root = Path("results/persistence_readout")
    root.mkdir(exist_ok=True)
    (root / f"{seed}.json").write_text(json.dumps(metrics, indent=2))
    print(seed, metrics)


if __name__ == "__main__":
    for i in (1, 2):
        run(i)
