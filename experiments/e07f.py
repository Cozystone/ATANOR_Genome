from pathlib import Path
import json
import torch as t
from .conjunction import Conjunction,nmse
from .e07b import train
from atcu.predictor import Modulated


@t.no_grad()
def transfer(m,w):
    g=t.Generator().manual_seed(w.seed+700000)
    effect=t.linalg.qr(t.randn(12,8,generator=g)).Q
    x,_,_,z=w.test()
    a,_,_,u=w.test(False)
    y=z[:,:12]@effect
    b=u[:32,:12]@effect
    def fit(p):
        return nmse((x@p)@t.linalg.pinv(a[:32]@p)@b,y)
    return dict(learned=fit(m.project.weight.T),raw=fit(t.eye(128)),
                random=fit(t.randn(128,16,generator=g)))


def run(seed,tag="e07f",model=Modulated):
    t.set_num_threads(1)
    evidence={}
    def test(m,w,phase):
        if w.n==12:
            evidence.update(transfer(m,w))
    r=train(seed,model,Conjunction,test)
    r["transfer"]=evidence
    r["gates"]["transfer"]=evidence["learned"]<=.10 and min(evidence["raw"],evidence["random"])>=.50
    print(seed,r["gates"],evidence,flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
