"""Preference changes on the same exogenous surfaces and hidden laws."""

from types import SimpleNamespace
import torch as t
from .motor_copy import trial


def metrics(w):
    choice = w > 0.5
    a, b, c = choice[[63, 127, 191]]
    return [
        float(x.float().mean())
        for x in (
            a != b,
            (a != b) & (a == c),
            (choice[40:] == choice[40]).all(0),
            (w[63] - w[127]).abs(),
        )
    ]


if __name__ == "__main__":
    for seed in (1, 2):
        for name, neutral in [
            ("continued", False),
            ("self_weight", False),
            ("self_weight", True),
        ]:
            track = SimpleNamespace(name=name, neutral=neutral, values=[])
            trial(seed, True, track=track)
            print(seed, name, neutral, metrics(t.stack(track.values)))
