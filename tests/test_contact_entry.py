import numpy as np
from experiments.contact_entry import burst


class ShortLife:
    def __init__(self, life):
        self.life = life
        self.commands = []

    def step(self, u):
        assert len(self.commands) < self.life
        self.commands.append(u)
        return np.zeros(70), np.zeros(2), len(self.commands) == self.life


def test_burst_stops_on_terminal():
    for count in range(1, 10):
        world = ShortLife(count)
        seq, done = burst(world, -1)
        assert len(seq) == min(8, count)
        assert world.commands == ([-1] * 3 + [0] * 5)[:count]
        assert done == (count <= 8)
