from pathlib import Path
import json
import torch as t
from .composition import World,nmse
from atcu.predictor import Predictor


@t.no_grad()
def audit(model,w):
    x,y,alt,z=w.test()
    a,b,_,_=w.test(False)
    pred=model(x)
    p=model.project.weight
    _,s,v=t.linalg.svd(p,full_matrices=False)
    return dict(held=nmse(pred,y),seen=nmse(model(a),b),
                nuisance=float((pred-model(alt)).square().sum()/y.square().sum()),
                overlap=float((v[:8]@w.sensor[:8].T).square().sum()/8),
                participation=float(s.square().sum().square()/s.pow(4).sum()))


def ok(d):
    return d["held"]<=.10 and d["held"]-d["seen"]<=.05 and d["nuisance"]<=.05


def run(seed,frozen,cls=Predictor,world=World):
    t.manual_seed(seed)
    w=world(seed)
    m=cls()
    m.project.requires_grad_(not frozen)
    opt=t.optim.Adam(m.parameters())
    row=dict(seed=seed,frozen=frozen,params=sum(p.numel() for p in m.parameters()))
    for j in range(2000):
        x,y=w.batch()
        loss=(m(x)-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if j==999:
            row["middle"]=audit(m,w)
    row.update(audit(m,w))
    return row


def experiment(tag,start,cls=Predictor,world=World):
    t.set_num_threads(1)
    rows=[]
    for seed in range(start,start+6):
        for frozen in (False,True):
            r=run(seed,frozen,cls,world)
            rows.append(r)
            print(seed,frozen,ok(r),*(round(r[k],4) for k in ("held","seen","nuisance","overlap","participation")),flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":
    experiment("e07",70001)
