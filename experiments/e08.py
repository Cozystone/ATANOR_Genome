from pathlib import Path
import json
import torch as t
from .field import Field
from atcu.agent import Agent


@t.no_grad()
def rollout(m,f,held,dark,shift=0):
    g=t.Generator().manual_seed(f.seed+110000+int(held))
    p=f.starts(held).repeat_interleave(512,0)
    h=m.encode(f.sense(p,g))
    for j in range(8):
        a=m.choose(h)
        p=t.where(f.hit(p)[:,None],p,f.step(p,a))
        if j==3:
            early=float(f.hit(p).float().mean())
        h=m.move(h,(a+shift)%4) if dark else m.encode(f.sense(p,g))
    by=f.hit(p).float().reshape(-1,512).mean(1)
    return dict(early=early,success=float(by.mean()),by=by.tolist())


@t.no_grad()
def effect(m,f):
    g=t.Generator().manual_seed(f.seed+120000)
    p=f.starts(True).repeat(128,1)
    h=m.encode(f.sense(p,g))
    pred=m.decode(m.candidates(h))
    angle=f.step(p[:,None],t.arange(4)).float()*(2*t.pi/5)
    clean=t.cat((angle.sin(),angle.cos()),-1)@f.mix[:4]
    return float((t.cdist(pred,clean).argmin(-1)==t.arange(4)).float().mean())


def gates(r):
    return dict(held=min(r[k]["success"] for k in ("dark","lit"))>=.80,
                old=min(r[k]["success"] for k in ("old_dark","old_lit"))>=.80,
                corners=min(r["dark"]["by"])>=.60,
                feedback=r["dark"]["success"]-r["shift"]["success"]>=.40,
                effect=r["effect"]>=.90)


def evaluate(m,f):
    r=dict(seed=f.seed,effect=effect(m,f),dark=rollout(m,f,True,True),
           lit=rollout(m,f,True,False),shift=rollout(m,f,True,True,1),
           old_dark=rollout(m,f,False,True),old_lit=rollout(m,f,False,False))
    r["gates"]=gates(r)
    return r


def train(seed,cls=Agent,align=False):
    t.set_num_threads(1)
    t.manual_seed(seed)
    f=Field(seed)
    m=cls()
    opt=t.optim.Adam(m.parameters())
    for j in range(2000):
        x,a,z,y,v=f.sample()
        if hasattr(m,"objective"):
            loss=m.objective(x,a,z,y,v)
        else:
            image,body=m(x,a)
            loss=(image-z).square().mean()+(body-t.stack((y,v),1)).square().sum(1).mean()
            if align:
                predicted=m.move(m.encode(x),a)
                loss=loss+(predicted-m.encode(z).detach()).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m,f


def save(tag,r):
    print(r["seed"],round(r["effect"],3),[round(r[k]["success"],3) for k in
            ("lit","dark","old_lit","old_dark","shift")],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{r['seed']}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    save("e08",evaluate(*train(int(sys.argv[1]))))
