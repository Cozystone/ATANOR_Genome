import numpy as np
from experiments.combinations import world


def test_unseen_pairs_and_balanced_effects():
    for bank in range(518002, 518006):
        seen, held, sign = world(256, bank)
        for f in (0, 1):
            assert np.all(np.sort(held[:, :, f], 1) == np.arange(4))
            assert not sign[:, f].sum(1).any()
        assert not (seen[:, :, None, :] == held[:, None, :, :]).all(-1).any()
        for phase in np.split(seen, 3, axis=1):
            for i in range(256):
                assert len(set(map(tuple, phase[i]))) == 12
