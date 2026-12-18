"""State-first correction on the CORE_V1 micro gates. Development seeds only.

    python -m experiments.core.micro            # six initialisations, all gates, about a minute on CPU
    python -m experiments.core.micro frozen     # same net, context never corrected (control)

Idea. A small context c persists across experiences. When an outcome arrives, c is corrected first: one damped
Gauss-Newton step that solves the being's own sensory prediction error in the coordinates of c. Only then the slow
connections learn, and what they learn from is the error that the carried state made on the NEXT experience.
So a change of law is absorbed by the state, and the connections are not dragged back and forth.
No direction matrix, no trace, no stored past: k numbers of state and one experience of derivative history.

World, budgets, read-out points and pass rules are those of docs/CORE_V1.md (experiments/core_world, core_gate,
core_update, core_life). The ATCU transition is used as the multiplicative step; everything else is new here.
"""

import copy
import json
import sys
from pathlib import Path
import torch as t
from torch import nn
from atcu.cell import transition
from ..core_world import draw, step, finish
from ..core_gate import rate, stream, passed as first
from ..core_update import trial, passed as second
from ..core_life import world

W, K, DAMP, OTHERS = 10, 2, 1.0, 4     # DAMP 1: the state moves only as far as it has become able to explain the error
OUT = Path(__file__).with_name("out")
EARN = False


class State(nn.Module):
    def __init__(self, correct=True, weigh=False, keep=False):
        super().__init__()
        self.correct, self.weigh, self.keep = correct, weigh, keep
        self.reach = 1.0                  # running size of its own state corrections
        self.earn = False                 # protect only by the share of error its corrections have removed so far
        self.before, self.after = 1e-9, 0.0
        self.sense = nn.Sequential(nn.Linear(2 + K, W), nn.Tanh())
        self.motor = nn.Linear(1 + K, 3 * W)
        self.read = nn.Linear(W, 2)
        self.body = nn.Linear(W, 1)
        self.opt = t.optim.Adam(self.parameters())

    def features(self, x, u, c):
        h = self.sense(t.cat([x, c], -1)).unsqueeze(1).expand(-1, u.size(1), -1)
        cc = c.unsqueeze(1).expand(-1, u.size(1), -1)
        a, b, d = self.motor(t.cat([u.unsqueeze(-1), u.unsqueeze(-1) * cc], -1)).chunk(3, -1)
        return transition(h, a, b, d)

    def sensed(self, x, u, c):
        return self.read(self.features(x, u, c))

    def logits(self, y, c):
        cc = c.unsqueeze(1).expand(-1, y.size(1), -1)
        return self.body(self.sense(t.cat([y, cc], -1))).squeeze(-1)

    @staticmethod
    def whole(logit):
        p = logit.sigmoid()
        return (1 - p) * (1 - (1 - .2) ** 2) + p * (1 - (1 - .8) ** 2)

    def values(self, x, u, c):
        return self.whole(self.logits(self.sensed(x, u, c), c))

    def corrected(self, x, u, y, c, graph=False, sign=1.0):
        """c after one experience: solve the sensory error of the executed command in the coordinates of c."""
        if not self.correct:
            return c
        with t.enable_grad():
            c = c if c.requires_grad else c.clone().requires_grad_(True)
            z = self.sensed(x, u, c)[:, 0]
            rows = [t.autograd.grad(z[:, j].sum(), c, create_graph=graph, retain_graph=True)[0] for j in range(2)]
            j = t.stack(rows, 1)                                   # n x 2 x K
            e = (y[:, 0] - z).unsqueeze(-1)
            lhs = j.transpose(1, 2) @ j + DAMP * t.eye(K)
            dc = t.linalg.solve(lhs, j.transpose(1, 2) @ e).squeeze(-1)
        new = c + sign * dc
        if not graph and sign == 1.0:
            self.reach += 0.01 * (float(dc.detach().square().sum(-1).mean().sqrt()) - self.reach)
        return new if graph else new.detach()

    def loss(self, x, u, y, s, c):
        """Per past: sensory error of the executed command plus the body read."""
        z = self.sensed(x, u, c)
        body = nn.functional.binary_cross_entropy_with_logits(self.logits(y, c), (s - .2) / .6, reduction="none")
        return (z - y).square().mean((1, 2)) + body.mean(1)

    def learn(self, last, now):
        """Slow step. The state that the last experience left is asked to predict this one; one experience of history.
        With weigh set, an experience that the state itself had to move far to explain teaches the connections less."""
        x, u, y, s = now
        if last is None:
            c = t.zeros(len(x), K)
        else:
            c = self.corrected(*last, graph=True)
        loss = self.loss(x, u, y, s, c)
        if self.weigh:
            moved = self.corrected(x, u, y, c.detach()) - c.detach()
            loss = loss / (1 + moved.square().sum(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        share = 1.0
        if self.earn and last is not None:
            with t.no_grad():                                   # this experience, read from the state before and after
                self.before += float((self.sensed(x, u, last[3]) - y).square().sum())
                self.after += float((self.sensed(x, u, c.detach()) - y).square().sum())
            share = min(1.0, max(0.0, 1 - self.after / self.before))
        if self.keep:
            self.spare(x[:1], u[:1], c[:1].detach(), share)
        self.opt.step()

    def forward(self, x, u, c):
        return self.sensed(x, u, c).flatten()

    def spare(self, x, u, c, share=1.0):
        """Take out of the step whatever would change what it would have predicted in OTHER states.
        Other states: its own state shifted by as much as its corrections usually move it. Nothing stored."""
        names = [n for n, _ in self.named_parameters()]
        params = {n: p.detach() for n, p in self.named_parameters()}
        far = c + self.reach * t.randn(OTHERS, K)
        xs, us = x.expand(OTHERS, -1), u.expand(OTHERS, -1)
        jac = t.func.jacrev(lambda q: t.func.functional_call(self, q, (xs, us, far)))(params)
        g = t.cat([jac[n].reshape(2 * OTHERS, -1) for n in names], 1)
        step = t.cat([p.grad.flatten() for _, p in self.named_parameters()])
        step = step - share * (g.T @ t.linalg.solve(g @ g.T + 1e-6 * t.eye(len(g)), g @ step))
        i = 0
        for _, p in self.named_parameters():
            p.grad.copy_(step[i:i + p.numel()].view_as(p))
            i += p.numel()


def experience(g, n, law):
    x, u = draw(g, n)
    u = u[:, :1]
    y = law(x, u)
    return x, u, y, finish(y, u)


def live(m, c, last, item):
    """One experience of the continuing being: slow step from the carried state, then the state is corrected."""
    m.learn(last, item)
    x, u, y, _ = item
    c = c.detach()
    return m.corrected(x, u, y, c), (x, u, y, c)


def past(m, g, n, c):
    """The carried state after one more experience under the original law: the same past for every branch."""
    x, u, y, _ = experience(g, n, step)
    return m.corrected(x, u, y, c.expand(n, -1))


@t.no_grad()
def gate1(m, c, g):
    x, u = draw(g, 512, True)
    y = step(x, u)
    s = finish(y, u)
    cc = past(m, g, 512, c).repeat(2, 1)
    z = m.sensed(x, u, cc)
    scores = {k: rate(m.whole(m.logits(p, cc)), s) for k, p in
              dict(normal=z, exchange=z.roll(512, 0), block=z * 0, actual=y).items()}
    for k, p in dict(mse=z, copy=x[:, None], shuffle=z.flip(1)).items():
        scores[k] = (p - y).square().mean().item()
    return scores


@t.no_grad()
def gate2(m, c, g):
    x, u, q, v = trial(g, 1024)
    cc = past(m, g, 1024, c)
    out = {}
    for name, p in (("same", 1), ("flip", -1)):
        y = step(x, u, p)
        truth = finish(step(q, v, p), v)
        arms = dict(normal=m.corrected(x, u, y, cc), frozen=cc, negative=m.corrected(x, u, y, cc, sign=-1.0),
                    fixed=m.corrected(x, u, y, cc, sign=0.25))        # same direction, a quarter of the solved length
        out[name] = {k: rate(m.values(q, v, a), truth) for k, a in arms.items()}
    return out


@t.no_grad()
def test(m, c, g):
    x, u, q, v = trial(g, 1024)
    cc = c.expand(len(x), -1)
    out = {}
    for k in "ABR":
        y = world(x, u, k)
        truth = finish(world(q, v, k), v)
        out[k] = rate(m.values(q, v, cc), truth)
        out[k + "1"] = rate(m.values(q, v, m.corrected(x, u, y, cc)), truth)
    return out


def prepare(seed, correct, weigh=False, keep=False):
    """Gate 1 budget (1024 single experiences under A), then gate 2 budget (1024 x 32 pasts with a random polarity)."""
    t.manual_seed(seed)
    m = State(correct, weigh, keep)
    m.earn = EARN
    g = stream(10000 + seed)
    c, last = t.zeros(1, K), None
    for _ in range(1024):
        c, last = live(m, c, last, experience(g, 1, step))
    one = gate1(m, c, stream(20000 + seed))
    g = stream(30000 + seed)
    for _ in range(1024):
        p0 = (2 * t.randint(2, (32, 1), generator=g) - 1).float()
        p1 = (2 * t.randint(2, (32, 1), generator=g) - 1).float()
        x0, u0, y0, _ = experience(g, 32, lambda x, u: step(x, u, p0))
        c0 = m.corrected(x0, u0, y0, t.zeros(32, K))                  # arrives in whatever state the past left
        e1 = experience(g, 32, lambda x, u: step(x, u, p1))
        e2 = experience(g, 32, lambda x, u: step(x, u, p1))
        m.learn((e1[0], e1[1], e1[2], c0), e2)
    c = t.zeros(1, K)
    return m, c, one, gate2(m, c, stream(40000 + seed))


def fresh(seed, k, correct, weigh=False, keep=False):
    t.manual_seed(seed)
    m = State(correct, weigh, keep)
    m.earn = EARN
    g = stream(10000 + seed)
    c, last = t.zeros(1, K), None
    for _ in range(1024):
        c, last = live(m, c, last, experience(g, 1, lambda x, u: world(x, u, k)))
    q, v = draw(stream(50000 + seed), 512, True)
    with t.no_grad():
        return rate(m.values(q, v, c.expand(len(q), -1)), finish(world(q, v, k), v))


def run(seed, path, ref, base, slow=True):
    """core_life.run with the state in place of the direction matrix. Same segments, read-out points and rules.
    Every path starts from a copy of the same prepared being; the optimiser starts anew, as in core_compare."""
    m, c = copy.deepcopy(base), t.zeros(1, K)
    m.opt = t.optim.Adam(m.parameters()) if slow else t.optim.SGD(m.parameters(), lr=0.0)
    g, h = stream(60000 + seed), stream(70000 + seed)
    history, old, last = [test(m, c, h)], {}, None
    ok = min(ref.values()) >= .8
    suffix = "1" if "R" in path else ""
    for name in path:
        n = 2048 if name == "M" else 1024
        for i in range(n):
            k = name if name != "M" else ("A" if t.rand(1, generator=g).item() < .5 else "B")
            c, last = live(m, c, last, experience(g, 1, lambda x, u: world(x, u, k)))
            if (i + 1) % (n // 4) == 0:
                row = test(m, c, h)
                history.append(row)
                for kk, r in old.items():
                    ok = ok and row[kk + suffix] >= r - .05
                if name == "M":
                    ok = ok and all(row[kk] >= ref[kk] - .05 for kk in "AB")
        for kk in ("AB" if name == "M" else name):
            ok = ok and row[kk + suffix] >= ref[kk] * .95
            old[kk] = row[kk + suffix]
    one, two = gate1(m, c, h), gate2(m, c, h)
    kept = first(one) and second(two)
    return dict(ok=bool(ok and kept), stream=bool(ok), history=history, retained=dict(gate1=one, gate2=two))


def main(correct=True, slow=True, tag="state", weigh=False, keep=False):
    t.set_num_threads(1)
    out = {}
    for seed in range(1, 7):
        base, _, one, two = prepare(seed, correct, weigh, keep)
        ref = {k: fresh(seed, k, correct, weigh, keep) for k in "ABR"}
        row = dict(gate1=one, gate1_ok=bool(first(one)), gate2=two, gate2_ok=bool(second(two)), ref=ref)
        for path in ("AB", "BA", "M", "ARA"):
            row[path] = run(seed, path, ref, base, slow)
        out[seed] = row
        row["share"] = min(1.0, max(0.0, 1 - base.after / base.before))
        print(seed, "share", round(row["share"], 3), "g1", row["gate1_ok"], round(one["normal"], 3), "g2", row["gate2_ok"],
              {k: round(v, 3) for k, v in two["flip"].items()}, "ref", {k: round(v, 2) for k, v in ref.items()},
              {p: (row[p]["ok"], row[p]["stream"]) for p in ("AB", "BA", "M", "ARA")}, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"micro_{tag}.json").write_text(json.dumps(out, indent=1) + chr(10))
    n = sum(p.numel() for p in State().parameters())
    print("parameters", n, "| gate 1", sum(r["gate1_ok"] for r in out.values()), "/6 | gate 2",
          sum(r["gate2_ok"] for r in out.values()), "/6 |",
          {p: f"{sum(r[p]['ok'] for r in out.values())}/6" for p in ("AB", "BA", "M", "ARA")},
          "| all", sum(all(r[p]["ok"] for p in ("AB", "BA", "M", "ARA")) and r["gate1_ok"] and r["gate2_ok"]
                       for r in out.values()), "/6")


if __name__ == "__main__":
    if "frozen" in sys.argv:
        main(correct=False, tag="frozen")
    elif "noslow" in sys.argv:
        main(slow=False, tag="noslow")
    elif "earn" in sys.argv:
        EARN = True
        main(keep=True, tag="earn")
    elif "keep" in sys.argv:
        main(keep=True, tag="keep")
    elif "weigh" in sys.argv:
        main(weigh=True, tag="weigh")
    else:
        main()
