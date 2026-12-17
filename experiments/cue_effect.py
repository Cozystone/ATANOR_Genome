"""Counterfactual sensory cue only, one movement on identical worlds."""

from pathlib import Path
import json, sys
import torch as t
import numpy as np
from .parallel_bodily import SelfForecast, Temporal, life, REGIMES
from .consequence import torque


class Cue:
    def __init__(self):
        self.rows = []
        self.pending = None

    def before(self, w):
        self.offset = len(w._log)

    def observe(self, w, offset, changes, h, i):
        if self.pending is not None:
            assert self.pending == i
            self.pending = None
        self.innovation = self.m.innovation(changes)

    def after(self, w, m, sense, body, h, z, a, s, light):
        if not sense[:64].any() or not any(
            e["type"] == "fruit" for e in w._log[self.offset :]
        ):
            return
        acts = []
        hits = []
        for value in (1.0, 0.0):
            obs = m.trace(z, a, s, self.innovation, t.tensor(value))
            if isinstance(m, SelfForecast):
                obs = m.observe(h[0, 0], z, s, self.innovation, t.tensor(value))
            _, state = m.cell(obs.reshape(1, 1, -1), h)
            zs = m.sense(t.tensor(sense[:64]).reshape(2, 32), t.arange(33))
            scores = m.predict(
                state[0].expand(33, -1), zs, t.full((33,), float(body[0]))
            )
            action = scores[:, 0].argmax().item()
            acts.append(action)
            copy = w.fork()
            for j in range(16 + abs(action - 16)):
                if copy.step(torque(action, j))[2]:
                    break
            hits.append(
                int(
                    any(
                        e["type"] == "bud" and e["k"] == w._h.k
                        for e in copy._log[len(w._log) :]
                    )
                )
            )
        self.pending = acts[int(light == 0.0)]
        self.rows.append([*hits, int(acts[0] != acts[1])])

    def finish(self, w):
        assert self.pending is None


def run(seed, live, feedback=False, sequential=False):
    m = SelfForecast(seed) if feedback else Temporal(seed)
    name = "self_forecast" if feedback else "temporal_body"
    if sequential:
        name = "sequential"
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    root = Path("results/self_forecast_cue" if feedback else "results/cue_effect")
    if sequential:
        root = Path("results/sequential_cue")
    root.mkdir(exist_ok=True)
    data = {}
    for regime in REGIMES:
        records = []
        for i in range(64):
            c = Cue()
            c.m = m
            result = life(
                m,
                720700 + i,
                regime,
                variable=True,
                audit=c,
                sensory=c.observe,
                live=live and regime == "volatile" and i == 0,
            )
            records.append(
                [
                    1 - result["died"],
                    len(c.rows),
                    *np.array(c.rows, dtype=int).reshape(-1, 3).sum(0).tolist(),
                ]
            )
        data[regime] = records
        x = np.array(records)
        print(
            seed,
            regime,
            x.sum(0),
            sum(x[:, 1] > 0),
            ((x[:, 3] - x[:, 2]) / np.maximum(1, x[:, 1])).mean(),
            flush=True,
        )
    (root / f"{seed}.json").write_text(json.dumps(data))


if __name__ == "__main__":
    run(int(sys.argv[1]), "--live" in sys.argv, "--feedback" in sys.argv)
