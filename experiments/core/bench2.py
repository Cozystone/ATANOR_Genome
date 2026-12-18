"""Bench, second edition: overlapping cues. Changes follow Astra's review (workroom #18).

    python -m experiments.core.bench2            # screening: writes x overlaps x six initialisations, plus the GRU
    python -m experiments.core.bench2 one delta 0.5 1

Against bench.py:
  cues      unit vectors with a set pairwise cosine RHO (0 = the old one-hot case). No object number reaches a being.
  history   the slow step looks back over the last SPAN experiences, whatever they were. Nothing is kept per object.
  read-out  D is reversed and read like A, B, C; what is held is read both before and after the settle contacts.
Two writes on the same addressed state M (value = M' cue):
  delta   M += cue (v_new - v)' / (cue.cue)
  rls     M += (P cue) (v_new - v)' / (cue.P cue),  P the running inverse second moment of the cues (Astra's rule)
v_new is in both cases the being's own sensory error solved in the coordinates of the value (three settles, gain R).
"""

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch as t
from torch import nn
from atcu.cell import transition
from ..core_world import draw, step, finish

OBJECTS, DIM, VALUE, B, W, SPAN, SETTLES = 4, 5, 2, 16, 16, 2, 3
STRENGTH = t.tensor([1.0, 0.7, 0.5, 0.85])
HAZARD, DEV, STRETCH, SETTLE, TILE = 0.02, 4000, 3000, 40, 64
LINES = dict(fix=0.90, others=0.95, kept=0.95, new=0.90)
OUT = Path(__file__).with_name("out")
RELATIVE = False
NOSENSE = False
ROTATE = False


def cues(rho):
    k = t.zeros(OBJECTS, DIM)
    k[:, :OBJECTS] = t.eye(OBJECTS) * math.sqrt(1 - rho)
    k[:, OBJECTS] = math.sqrt(rho)
    return k


class Bind(nn.Module):
    def __init__(self, write, w=W):
        super().__init__()
        self.kind, self.write, self.damp = write, write, 1.0
        self.blind_sense = NOSENSE                             # Astra (#38): the value reaches the command path only
        self.sense = nn.Sequential(nn.Linear(2 if NOSENSE else 2 + VALUE, w), nn.Tanh())
        self.motor = nn.Linear(1 + VALUE, 3 * w)
        self.read = nn.Linear(w, 2)
        self.taste = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
        self.opt = t.optim.Adam(self.parameters())

    def start(self, n):
        return t.zeros(n, DIM, VALUE), t.eye(DIM).repeat(n, 1, 1)

    def by_value(self, x, u, v):
        h = self.sense(x if self.blind_sense else t.cat([x, v], -1)).unsqueeze(1).expand(-1, u.size(1), -1)
        uu = u.unsqueeze(-1)
        a, b, d = self.motor(t.cat([uu, uu * v.unsqueeze(1).expand(-1, u.size(1), -1)], -1)).chunk(3, -1)
        return self.read(transition(h, a, b, d))

    @staticmethod
    def value(cue, state):
        return (state[0] * cue.unsqueeze(-1)).sum(1)

    def sensed(self, x, cue, u, state):
        return self.by_value(x, u, self.value(cue, state))

    def values(self, x, cue, u, state):
        return self.taste(self.sensed(x, cue, u, state)).squeeze(-1)

    def moved(self, x, u, y, v, graph=False):
        """How far one contact moves the value: its own sensory error solved in the value, settled SETTLES times."""
        with t.enable_grad():
            first = v.detach().clone().requires_grad_(True)
            cur = first
            for _ in range(SETTLES):
                z = self.by_value(x, u, cur)[:, 0]
                j = t.stack([t.autograd.grad(z[:, i].sum(), cur, create_graph=graph, retain_graph=True)[0]
                             for i in range(2)], 1)
                e = (y[:, 0] - z).unsqueeze(-1)
                jj = j @ j.transpose(1, 2)
                damp = self.damp * t.eye(2)
                if RELATIVE:                                   # Astra (#30): damping relative to this contact's sensitivity
                    damp = (self.damp * t.diagonal(jj, dim1=1, dim2=2).mean(1).detach() + 1e-8).view(-1, 1, 1) * t.eye(2)
                cur = cur + (j.transpose(1, 2) @ t.linalg.solve(jj + damp, e)).squeeze(-1)
                if not graph:
                    cur = cur.detach().requires_grad_(True)
        out = cur - first
        return out if graph else out.detach()

    def update(self, x, cue, u, y, state, graph=False, on=True):
        if not on:
            return state
        m, p = state
        dv = self.moved(x, u, y, self.value(cue, state), graph)
        if self.write == "rls":
            d = (p @ cue.unsqueeze(-1)).squeeze(-1)
            scale = (cue * d).sum(-1, keepdim=True)
            address = d / scale
            p = p - d.unsqueeze(2) * d.unsqueeze(1) / (1 + scale).unsqueeze(-1)
        else:
            address = cue / (cue * cue).sum(-1, keepdim=True)
        return m + address.unsqueeze(-1) * dv.unsqueeze(1), p

    def learn(self, begin, items, now):
        """Slow step: the state left by the last SPAN experiences is asked to predict this one."""
        x, cue, u, y, s = now
        state = begin
        for item in items:
            state = self.update(*item[:4], state, graph=True)
        loss = (self.sensed(x, cue, u, state) - y).square().mean() + \
            nn.functional.binary_cross_entropy_with_logits(self.taste(y).squeeze(-1), (s - .2) / .6)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with t.no_grad():                                      # how wrong its forecasts usually are -> the gain
            self.damp += 0.01 * ((self.sensed(x, cue, u, state) - y).square().mean().item() - self.damp)


class Recurrent(nn.Module):
    """Standard GRU carried across experiences; best setting of the first edition (back through 16, lr 0.01)."""

    def __init__(self, w=10, k=9, lr=1e-2):
        super().__init__()
        self.kind, self.k, self.span = "gru", k, 16
        self.cell = nn.GRUCell(2 + DIM + 1 + 2 + 2, k)
        self.sense = nn.Sequential(nn.Linear(2 + DIM + k, w), nn.Tanh())
        self.motor = nn.Linear(1 + k + DIM, 3 * w)
        self.read = nn.Linear(w, 2)
        self.taste = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
        self.opt = t.optim.Adam(self.parameters(), lr=lr)

    def start(self, n):
        return (t.zeros(n, self.k),)

    def sensed(self, x, cue, u, state):
        c = state[0]
        h = self.sense(t.cat([x, cue, c], -1)).unsqueeze(1).expand(-1, u.size(1), -1)
        uu = u.unsqueeze(-1)
        both = lambda v: v.unsqueeze(1).expand(-1, u.size(1), -1)
        a, b, d = self.motor(t.cat([uu, uu * both(c), uu * both(cue)], -1)).chunk(3, -1)
        return self.read(transition(h, a, b, d))

    def values(self, x, cue, u, state):
        return self.taste(self.sensed(x, cue, u, state)).squeeze(-1)

    def update(self, x, cue, u, y, state, graph=False, on=True):
        if not on:
            return state
        z = self.sensed(x, cue, u, state)
        new = self.cell(t.cat([x, cue, u, y[:, 0], y[:, 0] - z[:, 0]], -1), state[0])
        return (new if graph else new.detach(),)

    def learn(self, begin, items, now):
        state, loss = begin, 0.0
        for x, cue, u, y, s in items + [now]:
            z = self.sensed(x, cue, u, state)
            loss = loss + (z - y).square().mean() + nn.functional.binary_cross_entropy_with_logits(
                self.taste(y).squeeze(-1), (s - .2) / .6)
            state = self.update(x, cue, u, y, state, graph=True)
        self.opt.zero_grad(set_to_none=True)
        (loss / (len(items) + 1)).backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()


def meet(g, n, laws, shown, keys):
    obj = t.randint(shown, (n,), generator=g)
    x, uu = draw(g, n)
    u = uu[:, :1]
    y = step(x, u, (laws[t.arange(n), obj] * STRENGTH[obj]).unsqueeze(-1))
    return x, keys[obj], u, y, finish(y, u)


def tile(state):
    return tuple(s.repeat(TILE, *([1] * (s.dim() - 1))) for s in state)


@t.no_grad()
def chosen(m, g, state, laws, obj, keys):
    n = len(laws)
    x, v = draw(g, n)
    truth = finish(step(x, v, (laws[:, obj] * STRENGTH[obj]).unsqueeze(-1)), v)
    return (m.values(x, keys[obj].expand(n, -1), v, state).argmax(1) == truth.argmax(1)).float().mean().item()


@t.no_grad()
def contact(m, g, state, laws, obj, keys):
    n = len(laws)
    x, uu = draw(g, n)
    u = uu[:, :1]
    y = step(x, u, (laws[:, obj] * STRENGTH[obj]).unsqueeze(-1))
    return m.update(x, keys[obj].expand(n, -1), u, y, state)


def probe(m, g, state, laws, keys, old):
    """Reverse one law, give one contact, read. Averaged over which object was reversed. Per seed, not per copy."""
    state, laws = tile(state), laws.repeat(TILE, 1)
    out = dict(fix=0.0, others=0.0, unfixed=0.0, same=0.0)
    for i in range(old):
        turned = laws.clone()
        turned[:, i] *= -1
        after = contact(m, g, state, turned, i, keys)
        out["fix"] += chosen(m, g, after, turned, i, keys) / old
        out["unfixed"] += chosen(m, g, state, turned, i, keys) / old
        out["others"] += sum(chosen(m, g, after, turned, j, keys) for j in range(old) if j != i) / old / (old - 1)
        out["same"] += sum(chosen(m, g, contact(m, g, state, laws, i, keys), laws, j, keys)
                           for j in range(old)) / old / old
    return out


def kept(m, g, state, laws, objs, keys):
    state, laws = tile(state), laws.repeat(TILE, 1)
    return sum(chosen(m, g, state, laws, j, keys) for j in objs) / len(objs)


def life(job):
    global RELATIVE, NOSENSE
    kind, rho, seed = job
    RELATIVE, NOSENSE = "+rel" in kind, "+ns" in kind
    kind = kind.replace("+rel", "").replace("+ns", "")
    t.set_num_threads(1)
    t.manual_seed(seed)
    keys = cues(rho)
    if ROTATE:                                             # Astra (#45): one fixed rotation per life, no private axes
        q, _ = t.linalg.qr(t.randn(DIM, DIM, generator=t.Generator().manual_seed(3000 + seed)))
        keys = keys @ q
    m = Recurrent(2, 4) if kind == "gru-small" else Recurrent() if kind.startswith("gru") else Bind(kind)
    kind = "gru" if kind.startswith("gru") else kind
    span = m.span if kind == "gru" else SPAN
    stride = 2 if kind == "gru" and job[0] != "gru-every" else 1    # gru-every: as many slow steps as the bind being
    g, h = t.Generator().manual_seed(1000 + seed), t.Generator().manual_seed(2000 + seed)
    laws = (2 * t.randint(2, (B, OBJECTS), generator=g) - 1).float()
    state, begin, items, n, t0 = m.start(B), m.start(B), [], 0, time.time()

    def go(steps, shown, hazard, slow=True):
        nonlocal state, begin, items, laws, n
        for _ in range(steps):
            if hazard:
                flip = t.rand(B, OBJECTS, generator=g) < hazard
                flip[:, 3] = False
                laws = t.where(flip, -laws, laws)
            now = meet(g, B, laws, shown, keys)
            if slow:
                n += 1
                if n % stride == 0:
                    m.learn(begin, items, now)
                items.append(now)
                if len(items) > span:
                    with t.no_grad():
                        begin = m.update(*items.pop(0)[:4], begin)
            with t.no_grad():
                state = m.update(*now[:4], state)

    go(DEV, 3, HAZARD)
    unsettled = kept(m, h, state, laws, range(3), keys)
    go(SETTLE, 3, 0.0, slow=False)
    begin, items = tuple(s.clone() for s in state), []
    row = dict(kind=job[0], rho=rho, seed=seed, parameters=sum(p.numel() for p in m.parameters()),
               state_numbers=sum(s[0].numel() for s in state),
               before=dict(kept_unsettled=unsettled, kept=kept(m, h, state, laws, range(3), keys),
                           **probe(m, h, state, laws, keys, 3)), during=[])
    for _ in range(4):
        go(STRETCH // 4, 4, 0.0)
        row["during"].append(dict(kept=kept(m, h, state, laws, range(3), keys), new=kept(m, h, state, laws, [3], keys)))
    row["after"] = probe(m, h, state, laws, keys, 4)
    a, d = row["after"], row["during"]
    row["checks"] = dict(fix=a["fix"] >= LINES["fix"], others=a["others"] >= LINES["others"],
                         kept=min(r["kept"] for r in d) >= LINES["kept"], new=d[-1]["new"] >= LINES["new"])
    row["ok"] = all(row["checks"].values())
    row["seconds"] = round(time.time() - t0, 1)
    return row


def rotate():
    global ROTATE
    ROTATE = True


def show(r):
    a, b, d = r["after"], r["before"], r["during"]
    return (f"{r['kind']:11s} rho {r['rho']:.1f} p{r['parameters']:<5d} state {r['state_numbers']:<3d} seed {r['seed']} "
            f"{'PASS' if r['ok'] else 'fail'} | before kept {b['kept_unsettled']:.2f}>{b['kept']:.2f} fix {b['fix']:.2f} "
            f"others {b['others']:.2f} | kept min {min(x['kept'] for x in d):.2f} new {d[-1]['new']:.2f} | "
            f"after fix {a['fix']:.2f} (unfixed {a['unfixed']:.2f}) others {a['others']:.2f} same {a['same']:.2f} | {r['seconds']}s")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:2] == ["control"]:                          # after the fact: GRU updated at every experience, same seeds
        saved = json.loads((OUT / "bench2_final.json").read_text())
        with ProcessPoolExecutor(max_workers=8, initializer=rotate) as pool:
            rows = list(pool.map(life, [("gru-every", 0.5, s) for s in saved["seeds"]]))
        (OUT / "bench2_final_control.json").write_text(json.dumps(rows, indent=1) + chr(10))
        for r in rows:
            print(show(r), flush=True)
        print(f"gru-every parameters {rows[0]['parameters']} passed {sum(r['ok'] for r in rows)}/12",
              {c: sum(r["checks"][c] for r in rows) for c in LINES}, f"seconds {max(r['seconds'] for r in rows):.0f}")
    elif sys.argv[1:2] == ["final"]:                            # one confirmation: seeds drawn now, never written before
        import secrets
        cand = sys.argv[2]
        seeds = sorted(secrets.randbelow(900_000_000) + 100_000_000 for _ in range(12))
        jobs = [(k, 0.5, s) for k in (cand, "gru", "gru-small") for s in seeds]
        with ProcessPoolExecutor(max_workers=8, initializer=rotate) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / "bench2_final.json").write_text(json.dumps(dict(candidate=cand, seeds=seeds, rotated=True, rows=rows), indent=1) + chr(10))
        for k in (cand, "gru", "gru-small"):
            sel = [r for r in rows if r["kind"] == k]
            print(f"{k} parameters {sel[0]['parameters']} state {sel[0]['state_numbers']} passed {sum(r['ok'] for r in sel)}/12",
                  {c: sum(r["checks"][c] for r in sel) for c in LINES}, f"seconds {max(r['seconds'] for r in sel):.0f}")
    elif sys.argv[1:2] == ["rel"]:                              # Astra's two candidates on her write, overlapping cues
        kinds = ("rls+rel", "rls+ns", "rls+rel+ns")
        jobs = [(k, rho, s) for rho in (0.5,) for k in kinds for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / "bench2_rel.json").write_text(json.dumps(rows, indent=1) + chr(10))
        for rho in (0.5,):
            for k in kinds:
                sel = [r for r in rows if r["kind"] == k and r["rho"] == rho]
                print(f"rho {rho} {k} passed {sum(r['ok'] for r in sel)}/6", {c: sum(r["checks"][c] for r in sel) for c in LINES})
    elif sys.argv[1:2] == ["one"]:
        print(show(life((sys.argv[2], float(sys.argv[3]), int(sys.argv[4])))))
    else:
        jobs = [(k, rho, s) for rho in (0.0, 0.5) for k in ("delta", "rls", "gru") for s in range(1, 7)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = []
            for r in pool.map(life, jobs):
                rows.append(r)
                print(show(r), flush=True)
        (OUT / "bench2_screen.json").write_text(json.dumps(rows, indent=1) + chr(10))
        print()
        for rho in (0.0, 0.5):
            for k in ("delta", "rls", "gru"):
                sel = [r for r in rows if r["kind"] == k and r["rho"] == rho]
                pct = lambda f: f"{min(f(r) for r in sel) * 100:.0f}~{max(f(r) for r in sel) * 100:.0f}"
                print(f"rho {rho} {k:5s} parameters {sel[0]['parameters']} passed {sum(r['ok'] for r in sel)}/6",
                      {c: sum(r["checks"][c] for r in sel) for c in LINES}, "fix", pct(lambda r: r["after"]["fix"]),
                      "others", pct(lambda r: r["after"]["others"]))
