"""Fingerprint inherited predictors and final acquired connections separately."""
from atcu.genome import recipe, digest
from .grow12 import parents
from .e14 import model, t
import json


def lineage(seed):
    spec, dna = recipe()
    tag = spec["variant"]
    base, ctx = parents(seed)
    net = model(seed, tag)
    if (net.key.width, net.key.original.linear.out_features, type(net.dev).__name__) != (
            spec["candidates"], spec["key_width"], spec["gate"]):
        raise ValueError("developmental recipe mismatch")
    ancestor = digest((dna, base.state_dict(), ctx.state_dict(), net.state_dict()))
    lives = []
    for i in range(2):
        snap = t.load(f"runs/e14{tag}_{seed}_{i}.pt", weights_only=True)
        lives.append(digest((ancestor, snap["base"], snap["state"])))
    return dict(seed=seed, recipe=dna, inherited=ancestor, acquired=lives)


if __name__ == "__main__":
    t.set_num_threads(1)
    print(json.dumps([lineage(s) for s in range(11101,11107)], indent=2))
