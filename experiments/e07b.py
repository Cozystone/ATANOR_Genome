import json
from pathlib import Path
import torch as t
from .nested import Nested,nmse
from .e07 import ok,Predictor


@t.no_grad()
def probe(m,w):
    x,y,alt,_=w.test()
    a,b,_,_=w.test(False)
    pred=m(x)
    p=m.project.weight
    _,s,v=t.linalg.svd(p,full_matrices=False)
    eff=float(s.square().sum().square()/s.pow(4).sum())
    basis=v[:round(eff)]
    top=x@basis.T@basis
    return dict(n=w.n,held=nmse(pred,y),seen=nmse(m(a),b),
                nuisance=float((pred-m(alt)).square().sum()/y.square().sum()),
                overlap=float((v[:w.n]@w.sensor[:w.n].T).square().sum()/w.n),
                participation=eff,keep=nmse(m(top),y),drop=nmse(m(x-top),y))


def gates(phases):
    latest=[p[-1] for p in phases]
    dim=[r["participation"] for r in latest]
    return dict(new=all(ok(r) for r in latest),
                old=all(ok(r) and r["held"]<=latest[i]["held"]+.05
                        for p in phases for i,r in enumerate(p[:-1])),
                dimension=all(abs(r["participation"]-r["n"])<=2 for r in latest)
                          and all(b>a for a,b in zip(dim,dim[1:])),
                causal=all(r["keep"]<=.12 and r["drop"]>=.5 for r in latest))


def train(seed,model=Predictor,world=Nested,callback=None,continuation=None):
    t.manual_seed(seed)
    w=world(seed)
    m=model()
    opt=t.optim.Adam(m.parameters())
    phases=[]
    for n in (6,9,12):
        w.n=n
        for j in range(2000):
            x,y=w.batch()
            loss=(m(x)-y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        phase=[]
        for w.n in range(6,n+1,3):
            phase.append(probe(m,w))
        phases.append(phase)
        if callback:
            callback(m,w,phase)
    row=dict(seed=seed,phases=phases,gates=gates(phases))
    if continuation:
        continuation(m,w,opt,row)
    return row


def experiment(tag,seed,model=Predictor,world=Nested):
    t.set_num_threads(1)
    r=train(seed,model,world)
    print(seed,r["gates"],[[round(d["held"],3) for d in p] for p in r["phases"]],
          [round(p[-1]["participation"],2) for p in r["phases"]],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    experiment("e07b",int(sys.argv[1]))
