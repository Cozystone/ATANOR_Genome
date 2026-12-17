import numpy as np
import torch as t
from experiments import continuity, polarity


def test_pixel_path_has_no_goal_sensor(monkeypatch):
    def forbidden(*args):
        raise AssertionError("privileged sensor")

    monkeypatch.setattr(polarity, "scene", forbidden)
    monkeypatch.setattr(continuity, "scene", forbidden)
    monkeypatch.setattr(polarity, "pick", lambda head, h, x: h[:, 0].numpy())

    class Fake:
        def core(self, x):
            return None, x[:, 0, :1].unsqueeze(0)

        def __call__(self, x, choices):
            return (choices * x[:, 0, :1],)

    obs = t.zeros(2, 3, 19)
    obs[:, 0, 0] = t.tensor([-1.0, 1.0])

    def act(g):
        return continuity.reach(
            Fake(),
            None,
            None,
            None,
            g,
            np.ones(2),
            np.ones((3, 14)),
            np.zeros(2),
            observation=obs,
        )[1]

    assert np.array_equal(act(np.zeros(2)), act(np.ones(2)))
    assert not obs[:, 1:].any()
