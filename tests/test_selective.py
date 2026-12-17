import torch as t
from experiments.selective import Reader, features
from experiments.motifs_test import Feedback


def test_reader_does_not_use_future_or_other_lives():
    reader = Reader()
    keys = t.randn(12, 3, 16)
    m = Feedback(12)
    m.weights.normal_()
    rms = t.ones(12, 1)
    a = reader.score(features(keys[:, :1], m, rms)[:, 0])
    keys[:, 1:] = t.randn_like(keys[:, 1:])
    keys[1:, 0] = 0
    b = reader.score(features(keys, m, rms)[:, 0])
    t.testing.assert_close(a[0], b[0])


def test_combination_is_permutation_invariant():
    reader = Reader()
    x = t.randn(8, 3, 3)
    t.testing.assert_close(reader.combine(x), reader.combine(x.flip(1)))
