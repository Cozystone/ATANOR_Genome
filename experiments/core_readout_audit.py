"""Read-only audit of the 7731f16 learner. No training or world stepping."""
import copy
from pathlib import Path
import numpy as np
from .contact_learner import Learner


def audit(m, seed, count=128):
    rng = np.random.default_rng(seed)
    blank = copy.deepcopy(m)
    blank.w[:, :-1] = 0
    blank.quad[:, :-1] = 0
    blank.fast[:-1] = 0
    original = copy.deepcopy(m)
    changed = 0
    max_error = 0.0
    for _ in range(count):
        x = rng.uniform(-1, 1, 69).astype(np.float32)
        changed += int(original.decide(x) != blank.decide(x))
        u = rng.uniform(-1, 1, 16)
        f = m.features(x, u)
        actual = m.predict(x, u)[:, -1]
        direct = f @ m.w[:, -1] + u * m.fast[-1]
        max_error = max(max_error, float(np.ptp(actual - direct)))
    return changed, max_error


if __name__ == "__main__":
    for seed in range(1, 7):
        path = Path(f"runs/stream_continued_{seed}.npz")
        m = Learner(seed, True, "metric")
        with np.load(path) as p:
            for key in ("w", "p", "quad", "energy", "fast"):
                setattr(m, key, p[key])
        print(seed, *audit(m, seed))
    print({k: v.nbytes for k, v in vars(m).items() if isinstance(v, np.ndarray)})
    print("index bytes", sum(i.nbytes for i in m.indices))
