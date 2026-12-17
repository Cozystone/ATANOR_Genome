import numpy as np
import torch as t
import mujoco as mj
from experiments.continuity import (
    build,
    world,
    grid,
    make_head,
    NextMotion,
    reach,
    advance,
)
from experiments.live_arm import episode
from experiments.reach import Motion, Reach


def test_live_uses_same_observations_as_integrated_model():
    t.manual_seed(14)
    core = Reach(False)
    core.motion = Motion(True)
    head = make_head()
    head.motion = NextMotion()
    stream = build("aware")
    state = t.zeros(1, 16)
    for b, q in enumerate(grid()):
        m = world(b)
        d = mj.MjData(m)
        for sign in [-1, 1]:
            m.actuator_gear[0, 0] = [5.0, 7.5][b] * sign
            for g in (-0.77, 0.23):
                flags, commands, _, obs = reach(
                    core, head, stream, state, np.array([g]), np.array([sign]), q
                )
                next_state, ok, events = episode(core, head, stream, state, m, d, g)
                assert flags[0] == ok
                np.testing.assert_allclose(events[:, 0], commands[0])
                np.testing.assert_allclose(events, obs[0], atol=1e-6)
                t.testing.assert_close(next_state, advance(stream, state, obs))
                state = next_state
