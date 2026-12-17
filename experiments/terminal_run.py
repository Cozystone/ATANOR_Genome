import sys
from .picture_run import evaluate, grid

if __name__ == "__main__":
    for seed in map(int, sys.argv[3:] or [1, 2]):
        for b, q in enumerate(grid()):
            evaluate(seed, b, q, terminal=sys.argv[1], bank_base=int(sys.argv[2]))
