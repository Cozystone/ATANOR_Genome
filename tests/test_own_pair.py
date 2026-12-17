import torch as t
from experiments.own_pair import act, mechanics, movement
from experiments.volatility import motions, signals, remaining, Controller


def test_online_pair_and_first_response():
    t.manual_seed(515000)
    matrix = mechanics()[t.arange(64) % 2]
    u, v, s = t.randint(3, (3, 64, 192, 1)).float() - 1
    s = s.masked_fill(s == 0, 1)
    vel = t.zeros(64, 1)
    obs = []
    for j in range(192):
        x, vel = movement(matrix, vel, u[:, j], v[:, j], s[:, j])
        obs.append(x)
    y = motions(matrix, u, v, s)
    t.testing.assert_close(
        t.stack(obs, 1), signals(u, y[:, :, :3], remaining(u) * v, y[:, :, 3:4])
    )
    core = Controller()
    belief = t.randn(64, 16)
    image = t.randn(64, 17)
    first, _ = act(core, belief, matrix, vel, s[:, 0], image)
    other, _ = act(core, belief, matrix, -vel, -s[:, 0], -image)
    assert t.equal(first, other)
