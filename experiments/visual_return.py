import sys

STANDARD = "--standard" in sys.argv
PREFIX = "standard" if STANDARD else "eye"
import torch as t
from .eye import Eye
from .surface import run, grid


def evaluate(seed):
    extra = 2 * (seed - 1) if "--fresh" in sys.argv else None
    for random in (True, False):
        t.manual_seed(seed)
        eye = Eye(STANDARD)
        eye.random_eye = random
        if not random:
            eye.load_state_dict(t.load(f"runs/{PREFIX}_{seed}.pt", weights_only=True))
        for order in range(2):
            for b, q in enumerate(grid()):
                t.manual_seed(99301 + b if extra is None else 113501 + b + extra)
                run(
                    seed,
                    order,
                    b,
                    q,
                    False,
                    eye=eye,
                    bank=100 if extra is None else 200 + extra,
                )


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
