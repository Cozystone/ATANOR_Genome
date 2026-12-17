import numpy as np
import torch as t
from experiments.hidden_reach import HiddenAudit, Transport, P, F
from experiments.asymmetric import drive


def test_transport_can_stream_without_the_past():
    model = Transport()
    h = t.randn(8, 17)
    path = t.randn(8, 6)
    t.testing.assert_close(model(h, t.zeros_like(path)), h, atol=0, rtol=0)
    t.testing.assert_close(
        model(h, path), model(model(h, path[:, :3]), path[:, 3:]), atol=0, rtol=0
    )


def test_full_menu_ceiling_matches_all_three_plants():
    from experiments.spring import Spring
    from experiments.rotor import Rotor

    menu = np.stack(np.meshgrid(P, P, F), -1).reshape(-1, 3)
    rng = np.random.default_rng(190)
    for spring, linear in [(False, False), (True, False), (True, True)]:
        for b in (0, 1):
            arm = Spring(b, 1, linear) if spring else Rotor(b, 1)
            audit = object.__new__(HiddenAudit)
            audit.arm = arm
            audit.spring = spring
            d = arm.state.shape[1]
            arm.state = np.eye(d)[1:]
            for k in (3, 3, 8):
                arm.advance(np.zeros(d - 1), k)
            free = audit.tip()
            arm.state = np.zeros((3, d))
            for u, k in zip(np.eye(3), (3, 3, 8)):
                arm.advance(u, k)
            response = audit.tip()
            start = rng.normal(size=(len(menu), d))
            start[:, 0] = 0
            arm.state = start.copy()
            cmd = drive(menu, 2.5, False)
            for u, k in zip(cmd.T, (3, 3, 8)):
                arm.advance(u, k)
            np.testing.assert_allclose(
                audit.tip(), start[:, 1:] @ free + cmd @ response, atol=1e-10
            )
