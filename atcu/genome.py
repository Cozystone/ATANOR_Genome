"""Public reproducibility identifiers, never credentials or signatures."""
from pathlib import Path
from hashlib import sha256
import json
import torch


def digest(obj):
    def tree(x):
        if isinstance(x, torch.Tensor):
            data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            return ["tensor", str(x.dtype), list(x.shape), sha256(data.numpy()).hexdigest()]
        if isinstance(x, dict):
            return ["mapping", [[k, tree(x[k])] for k in sorted(x)]]
        if isinstance(x, (list, tuple)):
            return [type(x).__name__, list(map(tree, x))]
        return x
    return sha256(json.dumps(tree(obj), sort_keys=True, allow_nan=False).encode()).hexdigest()


def recipe():
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root/"genome/e14.json").read_text())
    sources = {p: (root/p).read_text(encoding="utf8") for p in spec["sources"]}
    return spec, digest((spec, sources))
