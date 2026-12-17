from experiments.feedback import impulses, LENGTHS, world, Physical, step
from experiments.continuity import build, grid
from experiments.free_reach import make_head
from experiments.reach import Motion, Reach
from experiments.polarity import NextMotion
from mujoco import rollout
import mujoco as mj
import numpy as np
import torch as t


def test_impulse_basis():
    rng = np.random.default_rng(9)
    commands = rng.uniform(-0.52, 0.52, (64, 4))
    for b in range(2):
        q = impulses(b)
        m = world(b)
        for sign in (-1, 1):
            m.actuator_gear[0, 0] = sign * [5, 7.5][b]
            path, _ = rollout.rollout(
                m,
                mj.MjData(m),
                np.zeros((len(commands), 3)),
                np.repeat(commands, LENGTHS, axis=1)[..., None],
            )
            np.testing.assert_allclose(path[:, :, 1], sign * commands @ q, atol=1e-10)
        tied = commands[:, [0, 0, 2, 3]]
        np.testing.assert_allclose(tied @ q, tied[:, 1:] @ grid()[b], atol=1e-10)


def test_causal_choices():
    t.manual_seed(5)
    n = Reach(False)
    n.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    net = Physical()
    net.motor.fast.fill_(1.0)
    goals = np.tile(np.linspace(-1, 1, 24), 2)
    signs = np.repeat([-1, 1], 24)
    for mode in ("own", "omit", "still"):
        c = step(
            (n, head, build("aware")),
            net,
            goals,
            signs,
            impulses(0),
            t.zeros(48, 16),
            mode,
        )[1]
        np.testing.assert_array_equal(*np.split(c[:, 0], 2))
        if mode != "own":
            np.testing.assert_array_equal(*np.split(c[:, 1], 2))


def test_integrated_choice_sequence_and_carried_state():
    from experiments.feedback_audit import closed
    from experiments.continuity import advance

    t.manual_seed(19)
    n = Reach(False)
    n.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    st = build("aware")
    net = Physical(True)
    net.motor.fast.fill_(1.0)
    g = np.linspace(-1, 1, 32)
    s = np.tile([-1, 1], 16)
    z = t.randn(32, 16)
    for b in (0, 1):
        q = impulses(b)
        ok, c, _, _, _ = step((n, head, st), net, g, s, q, z)
        live, d, state = closed((n, head, st), net, b, g, s, z, carry=True)
        np.testing.assert_array_equal(ok, live)
        np.testing.assert_array_equal(c, d)
        movements = np.diff((c @ q[:, [2, 5, 13]]) * s[:, None], axis=1, prepend=0)
        u = np.stack([(c[:, 0] + 2 * c[:, 1]) / 3, c[:, 2], c[:, 3]], axis=1)
        events = t.tensor(np.stack([u, movements], 2)).float()
        t.testing.assert_close(state, advance(st, z, events))
