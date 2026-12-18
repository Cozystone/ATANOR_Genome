"""The one bench: several independent objects, one-contact correction after a long stretch without change.

    python -m experiments.core.bench                # stage 0: three sizes x (solve, gru) x six initialisations
    python -m experiments.core.bench one solve 10 1 # a single being: kind, width, seed

World. Objects A, B, C each carry their own cue, their own strength and their own hidden law (the sign of what a
push does). Laws are independent: knowing one says nothing about another. A fourth object D first appears in the
stretch. One experience: an object, a push, the sensed result. A choice is between two opposite pushes.
Life.  development  DEV experiences; every law flips on its own with probability HAZARD per experience
       stretch      STRETCH experiences with no flip at all; slow learning stays on; D appears
Read.  after the stretch one law is reversed and ONE contact with that object is given. Then: is that object
       chosen right, are the other objects still chosen right, was everything kept during the stretch, was D learnt.
Two beings with the same reads and the same number of parameters; only how the carried state is updated differs:
  solve  the state is corrected by solving the being's own sensory error in the coordinates of the state
  gru    the state is updated by a learnt GRU cell that is given the last experience and the being's own error
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch as t
from torch import nn
from atcu.cell import transition
from ..core_world import draw, step, finish

OBJECTS, B, K, DAMP, VALUE, SPAN = 4, 16, 6, 1.0, 2, 4
STRENGTH = t.tensor([1.0, 0.7, 0.5, 0.85])
HAZARD, DEV, STRETCH, SETTLE, TILE = 0.02, 4000, 3000, 40, 64
OUT = Path(__file__).with_name("out")
EXACT, BOUND, GAIN, SETTLES = 0.0, 2.0, False, 1
LINES = dict(fix=0.90, others=0.95, kept=0.95, new=0.90)


class Being(nn.Module):
    def __init__(self, kind, w, k=K):
        super().__init__()
        self.kind = kind
        if kind == "bind":                    # state = one value of VALUE numbers per cue; the reads never see the cue
            k = OBJECTS * VALUE
            self.sense = nn.Sequential(nn.Linear(2 + VALUE, w), nn.Tanh())
            self.motor = nn.Linear(1 + VALUE, 3 * w)
        else:
            self.sense = nn.Sequential(nn.Linear(2 + OBJECTS + k, w), nn.Tanh())
            self.motor = nn.Linear(1 + k + OBJECTS, 3 * w)
        self.k, self.slot, self.past = k, None, None
        self.damp = EXACT if kind == "bind" and EXACT else DAMP
        self.bound = kind == "bind" and bool(EXACT)
        self.gain = kind == "bind" and GAIN                      # write by how wrong its forecasts usually are
        self.settle = SETTLES if kind == "bind" else 1
        self.read = nn.Linear(w, 2)
        self.taste = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
        if kind == "gru":
            self.cell = nn.GRUCell(2 + OBJECTS + 1 + 2 + 2, k)
        self.opt = t.optim.Adam(self.parameters())

    def value(self, cue, c):
        return (c.view(len(c), OBJECTS, VALUE) * cue.unsqueeze(-1)).sum(1)

    def by_value(self, x, u, v):
        h = self.sense(t.cat([x, v], -1)).unsqueeze(1).expand(-1, u.size(1), -1)
        uu = u.unsqueeze(-1)
        a, b, d = self.motor(t.cat([uu, uu * v.unsqueeze(1).expand(-1, u.size(1), -1)], -1)).chunk(3, -1)
        return self.read(transition(h, a, b, d))

    def solved(self, x, u, y, v, graph=False):
        """The value after one contact: the being's own sensory error, solved in the coordinates of the value.
        With settle > 1 the solve is repeated from where the last one ended, on the same contact."""
        with t.enable_grad():
            cur = v.detach().clone().requires_grad_(True)
            for _ in range(self.settle):
                z = self.by_value(x, u, cur)[:, 0]
                j = t.stack([t.autograd.grad(z[:, i].sum(), cur, create_graph=graph, retain_graph=True)[0]
                             for i in range(2)], 1)
                e = (y[:, 0] - z).unsqueeze(-1)
                dv = (j.transpose(1, 2) @ t.linalg.solve(j @ j.transpose(1, 2) + self.damp * t.eye(2), e)).squeeze(-1)
                cur = cur + dv
                if self.bound:                                   # exact write: the value stays inside a fixed range
                    cur = cur.clamp(-BOUND, BOUND)
                if not graph:
                    cur = cur.detach().requires_grad_(True)
        return cur if graph else cur.detach()

    def sensed(self, x, cue, u, c):
        if self.kind == "bind":
            return self.by_value(x, u, self.value(cue, c))
        h = self.sense(t.cat([x, cue, c], -1)).unsqueeze(1).expand(-1, u.size(1), -1)
        uu = u.unsqueeze(-1)
        both = lambda v: v.unsqueeze(1).expand(-1, u.size(1), -1)
        a, b, d = self.motor(t.cat([uu, uu * both(c), uu * both(cue)], -1)).chunk(3, -1)
        return self.read(transition(h, a, b, d))

    def values(self, x, cue, u, c):
        return self.taste(self.sensed(x, cue, u, c)).squeeze(-1)

    def update(self, x, cue, u, y, c, graph=False, on=True):
        """The carried state after one experience."""
        if not on:
            return c
        if self.kind == "bind":
            v = self.value(cue, c)
            write = (cue.unsqueeze(-1) * (self.solved(x, u, y, v) - v).unsqueeze(1)).view(len(c), -1)
            return c + write
        if self.kind == "gru":
            z = self.sensed(x, cue, u, c)[:, 0]
            new = self.cell(t.cat([x, cue, u, y[:, 0], y[:, 0] - z], -1), c)
            return new if graph else new.detach()
        with t.enable_grad():
            c = c if c.requires_grad else c.clone().requires_grad_(True)
            z = self.sensed(x, cue, u, c)[:, 0]
            j = t.stack([t.autograd.grad(z[:, i].sum(), c, create_graph=graph, retain_graph=True)[0]
                         for i in range(2)], 1)                              # n x 2 x k
            e = (y[:, 0] - z).unsqueeze(-1)
            dc = (j.transpose(1, 2) @ t.linalg.solve(j @ j.transpose(1, 2) + DAMP * t.eye(2), e)).squeeze(-1)
        new = c + dc
        return new if graph else new.detach()

    def remember(self, now, before):
        """Bounded derivative history: bind keeps the last contact per cue, gru keeps the last SPAN experiences."""
        x, cue, u, y, _ = now
        if self.kind == "bind":
            if self.slot is None:
                n = len(x)
                self.slot = dict(x=t.zeros(n, OBJECTS, 2), u=t.zeros(n, OBJECTS, 1), y=t.zeros(n, OBJECTS, 1, 2),
                                 v=t.zeros(n, OBJECTS, VALUE), has=t.zeros(n, OBJECTS, dtype=t.bool))
            i, obj = t.arange(len(x)), cue.argmax(1)
            if self.gain:
                with t.no_grad():
                    miss = (self.by_value(x, u, self.value(cue, before)) - y).square().mean().item()
                self.damp += 0.01 * (miss - self.damp)
            self.slot["x"][i, obj], self.slot["u"][i, obj], self.slot["y"][i, obj] = x, u, y
            self.slot["v"][i, obj], self.slot["has"][i, obj] = self.value(cue, before), True
        elif self.kind == "gru":
            if self.past is None:
                self.past = dict(start=before, items=[])
            self.past["items"].append((x, cue, u, y))
            if len(self.past["items"]) > SPAN:
                self.past["start"] = self.update(*self.past["items"].pop(0), self.past["start"])

    def learn(self, last, now):
        """Slow step: the state that earlier experience left is asked to predict this one."""
        x, cue, u, y, s = now
        if self.kind == "bind":
            if self.slot is None:
                z = self.by_value(x, u, t.zeros(len(x), VALUE))
            else:
                i, obj = t.arange(len(x)), cue.argmax(1)
                m = self.slot
                v = self.solved(m["x"][i, obj], m["u"][i, obj], m["y"][i, obj], m["v"][i, obj], graph=True)
                z = self.by_value(x, u, t.where(m["has"][i, obj].unsqueeze(-1), v, t.zeros_like(v)))
        elif self.kind == "gru" and self.past is not None:
            c = self.past["start"]
            for item in self.past["items"]:
                c = self.update(*item, c, graph=True)
            z = self.sensed(x, cue, u, c)
        else:
            c = self.update(*last, graph=True) if last is not None else t.zeros(len(x), self.k)
            z = self.sensed(x, cue, u, c)
        loss = (z - y).square().mean() + \
            nn.functional.binary_cross_entropy_with_logits(self.taste(y).squeeze(-1), (s - .2) / .6)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


def size(kind, w, k=K):
    return sum(p.numel() for p in Being(kind, w, k).parameters())


def matched(w, kind="solve"):
    """The GRU being whose parameter count is closest to the given being of width w."""
    goal = size(kind, w)
    return min(((ww, kk) for ww in range(3, w + 1) for kk in range(OBJECTS, 4 * K)),
               key=lambda p: abs(size("gru", *p) - goal))


def meet(g, n, laws, shown):
    """One experience for n parallel streams: an object among `shown`, a push, what is sensed."""
    obj = t.randint(shown, (n,), generator=g)
    cue = nn.functional.one_hot(obj, OBJECTS).float()
    x, uu = draw(g, n)
    u = uu[:, :1]
    y = step(x, u, (laws[t.arange(n), obj] * STRENGTH[obj]).unsqueeze(-1))
    return x, cue, u, y, finish(y, u)


@t.no_grad()
def chosen(m, g, c, laws, obj):
    """Share of right choices on object obj for fresh inputs, from the carried state."""
    n = len(c)
    cue = nn.functional.one_hot(t.full((n,), obj), OBJECTS).float()
    x, v = draw(g, n)
    truth = finish(step(x, v, (laws[:, obj] * STRENGTH[obj]).unsqueeze(-1)), v)
    return (m.values(x, cue, v, c).argmax(1) == truth.argmax(1)).float().mean().item()


@t.no_grad()
def contact(m, g, c, laws, obj, on=True):
    """State after exactly one contact with object obj under the given laws."""
    n = len(c)
    cue = nn.functional.one_hot(t.full((n,), obj), OBJECTS).float()
    x, uu = draw(g, n)
    u = uu[:, :1]
    y = step(x, u, (laws[:, obj] * STRENGTH[obj]).unsqueeze(-1))
    return m.update(x, cue, u, y, c, on=on)


def probe(m, g, c, laws, old=3):
    """Reverse one law, give one contact, read. Averaged over which of the old objects was reversed."""
    c, laws = c.repeat(TILE, 1), laws.repeat(TILE, 1)
    out = dict(fix=0.0, others=0.0, unfixed=0.0, same=0.0)
    for i in range(old):
        turned = laws.clone()
        turned[:, i] *= -1
        after = contact(m, g, c, turned, i)
        out["fix"] += chosen(m, g, after, turned, i) / old
        out["unfixed"] += chosen(m, g, c, turned, i) / old
        out["others"] += sum(chosen(m, g, after, turned, j) for j in range(old) if j != i) / old / (old - 1)
        out["same"] += sum(chosen(m, g, contact(m, g, c, laws, i), laws, j) for j in range(old)) / old / old
    return out


def kept(m, g, c, laws, objs):
    c, laws = c.repeat(TILE, 1), laws.repeat(TILE, 1)
    return sum(chosen(m, g, c, laws, j) for j in objs) / len(objs)


def life(job):
    kind, w, k, seed = job
    t.set_num_threads(1)
    t.manual_seed(seed)
    m = Being(kind, w, k)
    g, h = t.Generator().manual_seed(1000 + seed), t.Generator().manual_seed(2000 + seed)
    laws = (2 * t.randint(2, (B, OBJECTS), generator=g) - 1).float()
    c, last, t0 = t.zeros(B, m.k), None, time.time()

    def go(steps, shown, hazard, slow=True):
        nonlocal c, last, laws
        for _ in range(steps):
            if hazard:
                flip = t.rand(B, OBJECTS, generator=g) < hazard
                flip[:, 3] = False
                laws = t.where(flip, -laws, laws)
            now = meet(g, B, laws, shown)
            if slow:
                m.learn(last, now)
            x, cue, u, y, _ = now
            before = c.detach()
            c = m.update(x, cue, u, y, before)
            last = (x, cue, u, y, before)
            if slow and kind != "solve":
                m.remember(now, before)

    go(DEV, 3, HAZARD)
    go(SETTLE, 3, 0.0, slow=False)                      # every object met again, so that what is read is what it holds
    row = dict(kind=kind, width=w, state=m.k, seed=seed, parameters=sum(p.numel() for p in m.parameters()),
               before=dict(kept=kept(m, h, c, laws, range(3)), **probe(m, h, c, laws)), during=[])
    for _ in range(4):
        go(STRETCH // 4, 4, 0.0)
        row["during"].append(dict(kept=kept(m, h, c, laws, range(3)), new=kept(m, h, c, laws, [3])))
    row["after"] = probe(m, h, c, laws)
    a, d = row["after"], row["during"]
    row["checks"] = dict(fix=a["fix"] >= LINES["fix"], others=a["others"] >= LINES["others"],
                         kept=min(r["kept"] for r in d) >= LINES["kept"], new=d[-1]["new"] >= LINES["new"])
    row["ok"] = all(row["checks"].values())
    row["seconds"] = round(time.time() - t0, 1)
    return row


class Recurrent(nn.Module):
    """Standard GRU carried across experiences, trained by truncated backpropagation over whole windows."""

    def __init__(self, w, k, lr):
        super().__init__()
        self.kind, self.k = "gru", k
        self.cell = nn.GRUCell(2 + OBJECTS + 1 + 2 + 2, k)
        self.sense = nn.Sequential(nn.Linear(2 + OBJECTS + k, w), nn.Tanh())
        self.motor = nn.Linear(1 + k + OBJECTS, 3 * w)
        self.read = nn.Linear(w, 2)
        self.taste = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
        self.opt = t.optim.Adam(self.parameters(), lr=lr)

    sensed = Being.sensed
    values = Being.values

    def step(self, x, cue, u, y, c):
        z = self.sensed(x, cue, u, c)
        return z, self.cell(t.cat([x, cue, u, y[:, 0], y[:, 0] - z[:, 0]], -1), c)

    @t.no_grad()
    def update(self, x, cue, u, y, c, graph=False, on=True):
        return self.step(x, cue, u, y, c)[1] if on else c


def life_gru(job):
    w, k, span, lr, seed = job
    t.set_num_threads(1)
    t.manual_seed(seed)
    m = Recurrent(w, k, lr)
    g, h = t.Generator().manual_seed(1000 + seed), t.Generator().manual_seed(2000 + seed)
    laws = (2 * t.randint(2, (B, OBJECTS), generator=g) - 1).float()
    c, t0, n = t.zeros(B, k), time.time(), 0
    items, start, stride = [], [t.zeros(B, k)], max(1, span // 8)

    def go(steps, shown, hazard, slow=True):
        nonlocal c, laws, n
        for _ in range(steps):
            if hazard:
                flip = t.rand(B, OBJECTS, generator=g) < hazard
                flip[:, 3] = False
                laws = t.where(flip, -laws, laws)
            now = meet(g, B, laws, shown)
            x, cue, u, y, s = now
            if slow:
                items.append(now)
                if len(items) > span:
                    start[0] = m.update(*items.pop(0)[:4], start[0])
                n += 1
                if n % stride == 0:                              # back through the last `span` experiences
                    cc, loss = start[0], 0.0
                    for xx, qq, uu, yy, ss in items:
                        z, cc = m.step(xx, qq, uu, yy, cc)
                        loss = loss + (z - yy).square().mean() + nn.functional.binary_cross_entropy_with_logits(
                            m.taste(yy).squeeze(-1), (ss - .2) / .6)
                    m.opt.zero_grad(set_to_none=True)
                    (loss / len(items)).backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    m.opt.step()
            c = m.update(x, cue, u, y, c)

    go(DEV, 3, HAZARD)
    go(SETTLE, 3, 0.0, slow=False)
    items, start[0] = [], c.clone()                    # the settle steps are outside the derivative history
    row = dict(kind="gru", width=w, state=k, span=span, lr=lr, seed=seed,
               parameters=sum(p.numel() for p in m.parameters()),
               before=dict(kept=kept(m, h, c, laws, range(3)), **probe(m, h, c, laws)), during=[])
    for _ in range(4):
        go(STRETCH // 4, 4, 0.0)
        row["during"].append(dict(kept=kept(m, h, c.detach(), laws, range(3)), new=kept(m, h, c.detach(), laws, [3])))
    row["after"] = probe(m, h, c.detach(), laws)
    a, d = row["after"], row["during"]
    row["checks"] = dict(fix=a["fix"] >= LINES["fix"], others=a["others"] >= LINES["others"],
                         kept=min(r["kept"] for r in d) >= LINES["kept"], new=d[-1]["new"] >= LINES["new"])
    row["ok"] = all(row["checks"].values())
    row["seconds"] = round(time.time() - t0, 1)
    return row


def setup(tag):
    global EXACT, GAIN, SETTLES
    EXACT = 1e-4 if tag == "exact" else 0.0
    GAIN = tag in ("gain", "settle")
    SETTLES = 3 if tag == "settle" else 1


def show(r):
    a, b, d = r["after"], r["before"], r["during"]
    return (f"{r['kind']:5s} w{r['width']:<3d} k{r['state']:<2d} p{r['parameters']:<5d} seed {r['seed']} "
            f"{'PASS' if r['ok'] else 'fail'} | before fix {b['fix']:.2f} others {b['others']:.2f} kept {b['kept']:.2f} | "
            f"kept min {min(x['kept'] for x in d):.2f} new {d[-1]['new']:.2f} | after fix {a['fix']:.2f} "
            f"(unfixed {a['unfixed']:.2f}) others {a['others']:.2f} same {a['same']:.2f} | {r['seconds']}s")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        kind, w, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        ww, kk = (w, K) if kind != "gru" else matched(w, "bind")
        print(show(life((kind, ww, kk, seed))))
    elif sys.argv[1:2] == ["final"]:                      # frozen code, twelve initialisations never used before
        seeds = range(101, 113)
        with ProcessPoolExecutor(max_workers=8, initializer=setup, initargs=("settle",)) as pool:
            ours = list(pool.map(life, [("bind", 16, K, s) for s in seeds]))
            base = list(pool.map(life_gru, [(10, 9, 16, 1e-2, s) for s in seeds]))
        (OUT / "bench_final.json").write_text(json.dumps(dict(ours=ours, gru=base), indent=1) + chr(10))
        for name, rows in (("settle", ours), ("gru", base)):
            for r in rows:
                print(show(r), flush=True)
            print(name, "parameters", rows[0]["parameters"], "passed", sum(r["ok"] for r in rows), "/ 12",
                  {k: sum(r["checks"][k] for r in rows) for k in LINES}, flush=True)
    elif sys.argv[1:2] == ["gru"]:
        shapes = ((3, 4), (10, 9), (16, 16), (24, 32))
        jobs = [(w, k, span, lr, s) for w, k in shapes for span in (8, 16) for lr in (3e-3, 1e-2) for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(life_gru, jobs))
        (OUT / "bench_gru.json").write_text(json.dumps(rows, indent=1) + chr(10))
        pct = lambda sel, f: f"{min(f(r) for r in sel) * 100:.0f}~{max(f(r) for r in sel) * 100:.0f}"
        for w, k in shapes:
            for span in (8, 16):
                for lr in (3e-3, 1e-2):
                    sel = [r for r in rows if (r["width"], r["state"], r["span"], r["lr"]) == (w, k, span, lr)]
                    print(f"p{sel[0]['parameters']:<5d} span {span:<2d} lr {lr} pass {sum(r['ok'] for r in sel)}/6",
                          {c: sum(r["checks"][c] for r in sel) for c in LINES},
                          "fix before", pct(sel, lambda r: r["before"]["fix"]), "after", pct(sel, lambda r: r["after"]["fix"]),
                          "others", pct(sel, lambda r: r["after"]["others"]),
                          "kept", pct(sel, lambda r: min(x["kept"] for x in r["during"])),
                          "new", pct(sel, lambda r: r["during"][-1]["new"]),
                          f"{max(r['seconds'] for r in sel):.0f}s", flush=True)
    elif sys.argv[1:2] in (["bind"], ["exact"], ["gain"], ["settle"]):
        tag = sys.argv[1]
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 16
        gw, gk = matched(w, "bind")
        jobs = [("bind", w, K, s) for s in range(1, 7)]
        if tag == "bind":
            jobs += [("gru", gw, gk, s) for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=6, initializer=setup, initargs=(tag,)) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / f"bench_{tag}_{w}.json").write_text(json.dumps(rows, indent=1) + chr(10))
        for kind in ("bind", "gru"):
            sel = [r for r in rows if r["kind"] == kind]
            if not sel:
                continue
            print(kind, "parameters", sel[0]["parameters"], "passed", sum(r["ok"] for r in sel), "/ 6",
                  {k: sum(r["checks"][k] for r in sel) for k in LINES})
    else:
        widths = (10, 24, 48)
        jobs = []
        for w in widths:
            gw, gk = matched(w)
            jobs += [("solve", w, K, s) for s in range(1, 7)] + [("gru", gw, gk, s) for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / "bench_stage0.json").write_text(json.dumps(rows, indent=1) + chr(10))
        print()
        for w in widths:
            for kind in ("solve", "gru"):
                sel = [r for r in rows if r["kind"] == kind and (r["width"] == w if kind == "solve" else
                                                                 (r["width"], r["state"]) == matched(w))]
                print(kind, "size of width", w, "parameters", sel[0]["parameters"], "passed", sum(r["ok"] for r in sel), "/ 6",
                      {k: sum(r["checks"][k] for r in sel) for k in LINES})
