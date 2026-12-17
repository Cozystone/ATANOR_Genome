"""Post-harm neural input intervention from one physical state."""

import json, sys
from pathlib import Path
import torch as t
from .consequence_eval import Consequence, torque, life, pool


def meal(w, k):
    return next(
        (int(e["change"] > 0) for e in w._log if e["type"] == "fruit" and e["k"] == k),
        0,
    )


class Audit:
    k = None
    result = None

    def before(self, w):
        self.start = len(w._log)

    def after(self, w, m, sense, body, h, z, a, s, light):
        if self.k is not None or not light:
            return
        events = [e for e in w._log[self.start :] if e["type"] in ("fruit", "bud")]
        if len(events) != 1 or events[0]["type"] != "fruit" or events[0]["change"] >= 0:
            return
        self.k = events[0]["k"] + 1

        def branch(direction):
            other = w.fork()
            obs = m.trace(z, a, s, direction * (t.tensor(body[0]) - s), t.tensor(light))
            _, state = m.cell(obs.view(1, 1, -1), h)
            x, y = sense, body
            actions = t.arange(33)
            while not other._h.over and other._h.k == self.k:
                features = m.sense(t.tensor(x[:64]).reshape(2, 32), actions)
                stores = t.full((33,), float(y[0]))
                i = (
                    m.predict(state[0].expand(33, -1), features, stores)[:, 0]
                    .argmax()
                    .item()
                )
                bright = 1.0
                for j in range(32):
                    x, y, done = other.step(torque(i, j))
                    if done:
                        break
                    bright = min(bright, float(x[64]))
                if not done:
                    obs = m.trace(
                        features[i],
                        actions[i],
                        stores[i],
                        t.tensor(y[0]) - stores[i],
                        t.tensor(bright),
                    )
                    _, state = m.cell(obs.view(1, 1, -1), state)
            return meal(other, self.k)

        self.result = [branch(1), branch(-1)]

    def finish(self, w):
        if self.k is not None:
            assert self.result[0] == meal(w, self.k)


@t.no_grad()
def run(seed, live):
    m = Consequence(seed)
    m.interactions()
    m.load_state_dict(t.load(f"runs/contact_cross_{seed}.pt", weights_only=True))
    audits = [Audit() for _ in range(64)]
    rows = [
        life(m, 720200 + i, "volatile", live=live and i == 0, audit=a)
        for i, a in enumerate(audits)
    ]
    stable = pool([life(m, 720200 + i, "stable") for i in range(64)])
    out = dict(volatile=pool(rows), stable=stable, forks=[a.result for a in audits])
    root = Path("results/contact_forks")
    root.mkdir(exist_ok=True)
    (root / f"{seed}.json").write_text(json.dumps(out, indent=2))
    eligible = [x for x in out["forks"] if x is not None]
    print(
        seed,
        len(eligible),
        t.tensor(eligible).sum(0),
        64 - out["volatile"]["died"],
        64 - stable["died"],
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), "--live" in sys.argv)
