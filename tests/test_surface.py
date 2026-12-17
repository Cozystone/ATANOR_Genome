import numpy as np
from experiments.surface import stream


def test_conflicting_surfaces():
    rows = list(stream(0, 32))
    for life in range(32):
        a, b, c = (
            [r[1][life].numpy() for r in rows],
            [r[2][life] for r in rows],
            len(rows),
        )
        assert c == 132
        for offset, sign, minimum in [(64, -1, 0.77), (128, 1, 0.99)]:
            sim = np.array(a[:4]) @ np.array(a[offset : offset + 4]).T
            # Pair by maximum total overlap because order is shuffled.
            import itertools

            p = max(
                itertools.permutations(range(4)),
                key=lambda p: sum(sim[i, j] for i, j in enumerate(p)),
            )
            assert min(sim[i, j] for i, j in enumerate(p)) > minimum
            assert all(b[i] == sign * b[offset + j] for i, j in enumerate(p))
