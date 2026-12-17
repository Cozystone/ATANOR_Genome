from experiments.rotor import Rotor
import numpy as np


def test_velocity_persists():
    arm = Rotor(0, 2)
    arm.advance(np.ones(2) * 0.4, 3)
    start = arm.state.copy()
    arm.state[1, 2] = 0
    dz = arm.advance(np.zeros(2), 3)
    assert dz[0] > 0 and dz[1] == 0
    assert np.allclose(arm.state[:, 1], start[:, 1] + dz)
    assert np.allclose(arm.state[:, 0], 0.30)
