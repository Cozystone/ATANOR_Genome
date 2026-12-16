import json
from pathlib import Path
import sys
import torch as t
from .collision import challenge, read, score
from .e04f import replication
from .check_e04 import check, item_ok


class Probe:
    @t.no_grad()
    def __call__(self, net, env, rule, row):
        if not row["during"]:
            self.data = challenge(env, row["seed"], row["reverse"])
            row["paths"] = []
        (x,a),(q,b),y,_ = self.data

        def predict(v, commands):
            h = net(v.reshape(-1,8),commands.flatten(1))
            return net.decoder(h).view_as(v)

        w = predict(x,a)
        if not row["during"]:
            self.state = rule.blank(w[:,0])
            for i in (0,1):
                self.state = rule.observe(self.state,w[:,i],y[:,i])
        for key, commands in (("full",b),("skip",b[1:])):
            scores = read(rule,self.state,w,predict(q,commands),y)
            if key=="full":
                row["paths"].append({})
            row["paths"][-1][key] = scores if len(row["during"])==4 else scores[:1]


def passes(r, key):
    return all(item_ok(group) for point in r["paths"] for group in point[key])


def verdict(r):
    return (all(check(r,"common")) and r.get("projection_error",0)<=.10,
            passes(r,"full"),not passes(r,"skip"))


if __name__ == "__main__":
    seed=int(sys.argv[1])
    Path("runs").mkdir(exist_ok=True)
    for world in ("mixed","reversible"):
        rows=[replication(seed, order, "folded", mixed=world=="mixed",probe=Probe())
              for order in (False,True)]
        print(seed,world,[verdict(r) for r in rows],flush=True)
        Path(f"runs/e04k_{world}_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
