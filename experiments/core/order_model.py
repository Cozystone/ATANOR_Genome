"""Stage 2a with learners: tick-level stream of the order world (experiments/core/order.py).

    python -m experiments.core.order_model one rnn 3 1      # kind, state size, seed -> learning curve
    python -m experiments.core.order_model                  # screening

Per tick a being senses 7 numbers: its push (2), and on the tick after a reach where it reached (3), whether its
body found food (1) and that a reach happened (1). Everything else is silence: 16-32 empty ticks between events.
It answers on every tick with three numbers, its forecast of "found" for a reach to each place. Only on the ticks
where the world lets it reach is that answer used: the reach is drawn from those three forecasts.
Learning: the forecast of the reach it really made is pulled to what its body felt. Nothing else.

Candidates share everything but the state update:
  rnn   r' = tanh(W r + V o + b), set to zero once at birth (Astra, workroom #67)
  gru   a standard GRU cell of the same state size
No reset at any boundary, no search over candidates, no score table. The evaluator's paired read forks the stream.
"""

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch as t
from torch import nn

B, GAP, SPAN, SLOWEST = 32, (16, 32), 192, 256.0
OUT = Path(__file__).with_name("out")
PERM = {0: t.tensor([1, 0, 2]), 1: t.tensor([0, 2, 1])}          # X swaps places 0,1; Y swaps 1,2
LINES = dict(pairs=0.85, found=0.90, shuffled=0.25)   # and all four orders right >= 0.85 (Astra, #71)


class Being(nn.Module):
    def __init__(self, kind, k):
        super().__init__()
        self.kind, self.k = kind, k
        self.cell = nn.GRUCell(7, k) if kind.startswith("gru") else nn.RNNCell(7, k)
        self.read = nn.Linear(k, 3)
        # intrinsic time scales, fixed at birth and spread from 1 to SLOWEST ticks (Murray 2014; Tallec & Ollivier 2018)
        scale = t.exp(t.linspace(0, math.log(SLOWEST), k))
        self.register_buffer("leak", 1 / scale)
        if kind == "gruc":                                        # the same spread, as the GRU's starting gate bias
            with t.no_grad():
                self.cell.bias_hh[k:2 * k] = t.log((scale - 1).clamp_min(1e-3))
        self.opt = t.optim.Adam(self.parameters(), lr=3e-3)

    def forward(self, o, r):
        new = self.cell(o, r)
        r = r + self.leak * (new - r) if self.kind == "leak" else new
        return r, self.read(r)


class World:
    """B parallel streams. Each has its own schedule of pushes and reaches; nothing is ever reset."""

    def __init__(self, seed, n=B):
        self.g = t.Generator().manual_seed(seed)
        self.n = n
        self.food = t.randint(3, (n,), generator=self.g)
        self.wait = self.gap()
        self.left = t.randint(1, 4, (n,), generator=self.g)       # pushes before the next reach
        self.last = t.zeros(n, 5)                                 # what the last reach left to be sensed

    def gap(self):
        return t.randint(GAP[0], GAP[1] + 1, (self.n,), generator=self.g)

    def tick(self):
        """Advance one tick. Returns the observation and the mask of streams that must reach now."""
        o = t.zeros(self.n, 7)
        o[:, 2:] = self.last
        self.last = t.zeros(self.n, 5)
        self.wait -= 1
        due = self.wait <= 0
        push = due & (self.left > 0)
        kind = t.randint(2, (self.n,), generator=self.g)
        for k in (0, 1):
            m = push & (kind == k)
            o[m, k] = 1.0
            self.food[m] = PERM[k][self.food[m]]
        self.left[push] -= 1
        self.wait[push] = self.gap()[push]
        return o, due & ~push

    def reach(self, mask, place):
        found = (place == self.food) & mask
        self.last[mask] = 0
        self.last[mask, :3] = nn.functional.one_hot(place[mask], 3).float()
        self.last[mask, 3] = found[mask].float()
        self.last[mask, 4] = 1.0
        self.left[mask] = t.randint(1, 4, (int(mask.sum()),), generator=self.g)
        self.wait[mask] = self.gap()[mask]
        return found


def grow(kind, k, seed, ticks, report=None):
    t.manual_seed(seed)
    m, w = Being(kind, k), World(1000 + seed)
    r = t.zeros(B, k)
    loss, n, hits, tries, curve = 0.0, 0, 0, 0, []
    for i in range(ticks):
        o, ask = w.tick()
        r, y = m(o, r)
        if ask.any():
            place = t.distributions.Categorical(logits=4 * y.detach()).sample()
            found = w.reach(ask, place)
            mine = y.gather(1, place[:, None]).squeeze(1)
            loss = loss + (nn.functional.binary_cross_entropy_with_logits(mine, found.float(), reduction="none") * ask).sum()
            n += int(ask.sum())
            hits += int(found.sum())
            tries += int(ask.sum())
        if (i + 1) % SPAN == 0:
            if n:
                m.opt.zero_grad(set_to_none=True)
                (loss / n).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                m.opt.step()
            r, loss, n = r.detach(), 0.0, 0
        if report and (i + 1) % report == 0:
            curve.append(round(hits / max(tries, 1), 3))
            hits = tries = 0
    return m, w, r.detach(), curve


@t.no_grad()
def paired(m, w, r, seed, rounds=200):
    """Fork the grown stream: live on with greedy reaches, and before each reach of a two-push round read both orders."""
    g = t.Generator().manual_seed(5000 + seed)
    both = one = four = total = hits = tries = shuffled_both = 0
    food, n = w.food.clone(), B

    def quiet(r, o=None):
        for _ in range(int(t.randint(GAP[0], GAP[1] + 1, (1,), generator=g))):
            r, y = m(t.zeros(n, 7) if o is None else o, r)
            o = None
        return r, y

    def pushed(r, food, kind):
        o = t.zeros(n, 7)
        o[:, kind] = 1.0
        return quiet(r, o)[0], PERM[kind][food]

    last = t.zeros(n, 5)
    for _ in range(rounds):
        o = t.zeros(n, 7)
        o[:, 2:] = last
        r, y = quiet(r, o)
        ends, mixed = {}, {}
        for seq in ((0, 0), (0, 1), (1, 0), (1, 1)):              # the same past, then each of the four orders
            rr, ff = r, food
            for kind in seq:
                rr, ff = pushed(rr, ff, kind)
            yy = m.read(rr)
            ends[seq] = yy.argmax(1) == ff
            mixed[seq] = yy.roll(1 + seq[0], 0).argmax(1) == ff   # another stream's forecasts; a different donor per order (Astra, #82)
        both += int((ends[(0, 1)] & ends[(1, 0)]).sum())
        one += int((ends[(0, 1)] ^ ends[(1, 0)]).sum())
        four += int((ends[(0, 0)] & ends[(0, 1)] & ends[(1, 0)] & ends[(1, 1)]).sum())
        shuffled_both += int((mixed[(0, 1)] & mixed[(1, 0)]).sum())
        total += n
        for _ in range(int(t.randint(1, 4, (1,), generator=g))):  # then the life goes on with a real round
            r, food = pushed(r, food, int(t.randint(2, (1,), generator=g)))
        place = m.read(r).argmax(1)
        found = place == food
        hits += int(found.sum())
        tries += n
        last = t.zeros(n, 5)
        last[:, :3] = nn.functional.one_hot(place, 3).float()
        last[:, 3], last[:, 4] = found.float(), 1.0
    return dict(pairs=both / total, one=one / total, four=four / total, found=hits / tries, shuffled=shuffled_both / total)


def life(job):
    kind, k, seed, ticks = job
    t.set_num_threads(1)
    t0 = time.time()
    m, w, r, curve = grow(kind, k, seed, ticks, report=ticks // 10)
    row = dict(kind=kind, state=k, seed=seed, ticks=ticks, parameters=sum(p.numel() for p in m.parameters()),
               curve=curve, **paired(m, w, r, seed))
    row["ok"] = row["four"] >= LINES["pairs"] and row["pairs"] >= LINES["pairs"] and row["found"] >= LINES["found"] and row["shuffled"] <= LINES["shuffled"]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def show(r):
    return (f"{r['kind']:4s} state {r['state']:<2d} p{r['parameters']:<4d} seed {r['seed']} {'PASS' if r['ok'] else 'fail'} | "
            f"pairs both {r['pairs']:.2f} one {r['one']:.2f} all four {r['four']:.2f} | found {r['found']:.2f} | forecasts shuffled {r['shuffled']:.2f} | "
            f"curve {r['curve']} | {r['seconds']}s")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:2] == ["final"]:                            # one confirmation, seeds drawn now
        import secrets
        seeds = sorted(secrets.randbelow(900_000_000) + 100_000_000 for _ in range(12))
        jobs = [(kind, 8, s, 2000000) for kind in ("gruc", "gru") for s in seeds]
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / "order_final.json").write_text(json.dumps(dict(seeds=seeds, rows=rows), indent=1) + chr(10))
        for kind in ("gruc", "gru"):
            sel = [r for r in rows if r["kind"] == kind]
            print(kind, "parameters", sel[0]["parameters"], "passed", sum(r["ok"] for r in sel), "/ 12")
    elif sys.argv[1:2] == ["one"]:
        ticks = int(sys.argv[5]) if len(sys.argv) > 5 else 60000
        print(show(life((sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), ticks))))
    else:
        ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 2000000
        arms = ((sys.argv[2], 8),) if len(sys.argv) > 2 else (("gru", 8),)
        jobs = [(kind, k, s, ticks) for kind, k in arms for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / f"order_screen_{arms[0][0]}.json").write_text(json.dumps(rows, indent=1) + chr(10))
        for kind, k in arms:
            sel = [r for r in rows if (r["kind"], r["state"]) == (kind, k)]
            print(kind, k, "parameters", sel[0]["parameters"], "passed", sum(r["ok"] for r in sel), "/ 6")
