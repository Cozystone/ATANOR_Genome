import numpy as np
import torch
from experiments.free_reach import P, F, world, dynamics, make_head, hit
from experiments.load_reach import integrate
from experiments.polarity import experience, NextMotion
from experiments.reach import Reach, Motion


def test_all_signed_sequences():
    u = np.stack(np.meshgrid(P, P, F, indexing="ij"), -1).reshape(-1, 3)
    for b in range(2):
        m = world(b)
        paths = dynamics(m, u[:, :2], u[:, 2])
        for sign in (1, -1):
            m.actuator_gear[0, 0] = sign * [5.0, 7.5][b]
            np.testing.assert_allclose(
                integrate(m, u[:, :2], u[:, 2]), sign * paths, atol=1e-10
            )


def test_unobservable_sign_never_changes_first_decision():
    torch.manual_seed(18)
    n = Reach(False)
    n.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    goals = np.tile(np.linspace(-0.55, 0.55, 64), 2)
    sign = np.repeat([-1.0, 1.0], 64)
    q = dynamics(world(0), np.eye(3)[:, :2], np.eye(3)[:, 2])
    for mode in ["own", "zero", "omit"]:
        ok, c, *_ = experience(n, head, goals, sign, q, mode)
        np.testing.assert_array_equal(c[:64, 0], c[64:, 0])
        if mode != "own":
            np.testing.assert_array_equal(c[:64, 1], c[64:, 1])
        np.testing.assert_array_equal(ok, hit(goals, sign * (c @ q[:, -1])))
