import numpy as np
from experiments.action_forks import counts


def test_mixed_rank_excludes_uniform_outcomes():
    scores = np.array([[3, 2, 1], [1, 2, 3], [1, 1, 1], [1, 2, 3], [3, 2, 1]])
    ok = np.array([[1, 0, 0]] * 3 + [[1, 1, 1], [0, 0, 0]], dtype=bool)
    stats, top = counts(scores, ok)
    assert stats == [5, 3, 4, 3, 1.5]
    assert top.tolist() == [True, False, True, True, False]
