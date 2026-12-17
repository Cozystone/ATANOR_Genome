import numpy as np
import torch as t
from experiments.mixed_reach import Mixed, schedule, reachable
from experiments.asymmetric import Ceiling


def test_balanced_motion_control():
    phase, donor = schedule(128, 39100)
    assert np.array_equal(phase[donor], phase)
    assert np.all(donor != np.arange(128))
    assert np.all(donor % 2 == np.arange(128) % 2)
    np.testing.assert_array_equal(np.sort(donor), np.arange(128))
    np.testing.assert_array_equal(np.bincount(phase), [32] * 4)


def test_same_life_only_except_deliberate_control():
    m = object.__new__(Mixed)
    m.n = 16
    m.phase, m.donor = schedule(m.n, 5)
    m.active = m.phase == 1
    m.codebook = t.zeros(6, m.n, 17)
    m.single = m.net = lambda x, d: x + d
    d = t.arange(96.0).view(6, 16)
    m.move(d)
    a = m.active
    assert not m.codebook[:, ~a].any()
    assert not m.codebook[[0, 3, 5]].any()
    t.testing.assert_close(m.codebook[1, a, 0], -d[1, a])
    t.testing.assert_close(m.codebook[2, a, 0], -d[2, m.donor[a]])
    t.testing.assert_close(m.codebook[4, a, 0], d[4, a])


def test_rotor_wrap_keeps_equivalent_targets():
    c = Ceiling(0, False)
    angles = np.array([0, 2 * np.pi, -2 * np.pi])
    assert reachable(c, angles, np.zeros((3, 3)), np.zeros(3), np.ones(3), False).all()
