import torch as t
from experiments.modulate import reversals


def test_reversal_pair():
    streams = [t.Generator().manual_seed(514001) for _ in range(2)]
    for _ in range(3):
        a, b = [reversals(512, 192, g, bool(i)) for i, g in enumerate(streams)]
        assert not a[:, 0].any() and not b[:, 0].any()
        assert t.equal(a.diff().abs().sum(1), b.diff().abs().sum(1))
        assert not t.equal(a, b)
        assert t.equal(streams[0].get_state(), streams[1].get_state())
        for row in b:
            gaps = row.diff().nonzero().flatten().diff()
            if gaps.numel():
                assert gaps.max() - gaps.min() <= 1
