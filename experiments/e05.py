"""Alternating development with persistent dense and active-span readouts."""
import json
import sys
from pathlib import Path
import torch as t
from atcu.span import Span
from .e04 import score, motion
from .e04k import Probe, verdict, item_ok, replication


class Growth(Probe):
    def __call__(self, net, env, rule, row):
        super().__call__(net, env, rule, row)
        if not row["during"]:
            self.rules = rule, Span(rule)
            self.y = self.data[2].clone()
            self.states = [r.blank(self.data[0][0][:,0]) for r in self.rules]
            row["growth"] = []
            self.measure(net, row, 0)
        elif len(row["during"]) == 4:
            self.measure(net, row, 1)

    @t.no_grad()
    def measure(self, net, row, phase):
        def predict(inputs):
            x, a = inputs
            return net.decoder(net(x.flatten(0,1),a.flatten(1))).view_as(x)
        w, q = map(predict, self.data[:2])
        def scores(n):
            return [score(s,q,self.y)[:n] for s in self.states]
        before = scores((0,2,4,4)[phase])
        gap = 0.
        for i in ((0,1),(2,3),(0,),(2,))[phase]:
            if phase >= 2:
                self.y[:,i].neg_()
            self.states = [r.observe(s,w[:,i],self.y[:,i])
                           for r,s in zip(self.rules,self.states)]
            gap = max(gap,float((self.states[0][0]-self.states[1][0]).abs().max()))
        after = scores(2 if phase == 0 else 4)
        row["growth"].append(dict(before=before,after=after,gap=gap,
                                  rank=self.states[1][1].size(-1)))

    def extend(self, net, train, tests, row):
        for phase in (2,3):
            for j in range(1000*phase,1000*(phase+1)):
                train(j,phase%2)
            self.measure(net,row,phase)
            row["growth"][-1]["motion"] = [motion(net,d) for d in tests]


def gates(r):
    g = r["growth"]
    return [all(verdict(r)), all(m<=.02 and a>=.90 for d in g for m,a in d.get("motion",[])),
            all(item_ok(s) for d in g for s in d["before"]+d["after"]),
            max(d["gap"] for d in g)<=1e-8]


if __name__ == "__main__":
    seed = int(sys.argv[1])
    rows = []
    for reverse in (False,True):
        p = Growth()
        r = replication(seed,reverse,"folded",mixed=True,probe=p,continuation=p.extend)
        print(seed,reverse,gates(r),flush=True)
        rows.append(r)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e05_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
