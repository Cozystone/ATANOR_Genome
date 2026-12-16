import json
from pathlib import Path
import torch as t
from .e04 import fast
from .e07f import Conjunction,Modulated,nmse,train


@t.no_grad()
def online(seed,a,b,x,y):
    rule=fast(62101+(seed-70601)%3)
    state=rule.blank(a.new_zeros(8,a.size(1),dtype=t.double))
    errors=[]
    for i in range(128):
        state=rule.observe(state,a[i].double().expand(8,-1),b[i].double())
        if i in (31,127):
            errors.append(nmse(x.double()@state[0].T,y.double()))
    return errors


@t.no_grad()
def transfer(m,w):
    g=t.Generator().manual_seed(w.seed+700000)
    effect=t.linalg.qr(t.randn(12,8,generator=g)).Q
    x,_,_,z=w.test()
    u=w.latent(128,g,False)
    a,_=w.render(u,g)
    y,b=z[:,:12]@effect,u[:,:12]@effect
    p=m.project.weight.T
    rnd=t.randn(128,16,generator=g)
    return dict(learned=online(w.seed,a@p,b,x@p,y),
        raw=online(w.seed,a,b,x,y),
        random=online(w.seed,a@rnd,b,x@rnd,y),
        shuffled=online(w.seed,a@p,b.roll(1,0),x@p,y),
        irrelevant=online(w.seed,a@p,u[:,12:24]@effect,x@p,z[:,12:24]@effect))


def passed(e):
    return (e["learned"][-1]<=.10 and min(e["raw"][-1],e["random"][-1])>=.30
            and e["shuffled"][-1]>=.50)


def run(seed,tag="e07g"):
    t.set_num_threads(1)
    evidence={}
    def test(m,w,phase):
        if w.n==12:
            evidence.update(transfer(m,w))
    r=train(seed,Modulated,Conjunction,test)
    r["online"]=evidence
    r["gates"]["online"]=passed(evidence)
    print(seed,r["gates"],evidence["learned"],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
