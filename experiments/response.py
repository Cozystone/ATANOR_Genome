"""Streaming response estimate for one stable development life."""

import torch as t


class Response:
    def __init__(self, n, device):
        self.energy = t.zeros(n, device=device)
        self.cross = t.zeros_like(self.energy)

    def predict(self):
        return self.cross / self.energy.masked_fill(self.energy == 0, 1)

    def observe(self, command, displacement):
        self.cross.add_(command * displacement)
        self.energy.add_(command.square())
