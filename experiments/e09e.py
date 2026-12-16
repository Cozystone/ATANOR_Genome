from pathlib import Path
import json
import torch as t
from atcu.forecast import Forecast
from .belt import Belt,whole


def input_row(x,previous):
    return t.cat((x,t.nn.functional.one_hot(previous,2).float()),1)


def train(seed,cls=Forecast,average=None,continuation=False):
    t.set_num_threads(1)
    t.manual_seed(seed)
    net=cls()
    opt=t.optim.Adam(net.parameters())
    w=getattr(net,"world",Belt)(seed,128,100000)
    h=None
    last=t.zeros(w.n,dtype=t.long)
    for step in range(1,2001):
        xs,acts,ys=[],[],[]
        for j in range(9):
            if j%3==0:
                w.arrive()
            xs.append(input_row(w.sense(j%3),last))
            last=w.bits()
            acts.append(last)
            delta=w.act(j%3,last)
            ys.append(whole(w.store) if getattr(net,"endpoint",False) else delta)
        pred,h=net(t.stack(xs,1),h)
        h=h.detach()
        sel=pred.gather(2,t.stack(acts,1)[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        near,far=sel.unbind(-1)
        loss=(near-t.stack(ys,1)).square().mean()
        target=pred.detach()[:,1:,:,0].amax(-1)
        if getattr(net,"endpoint",False):
            target=.03*t.stack(ys,1)[:,:-1]+.97*target
        loss=loss+(far[:,:-1]-target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if average is not None:
            average(net,step)
    if continuation=='optimizer':
        return net,w,h,last,opt
    return (net,w,h,last) if continuation else net


@t.no_grad()
def read(net,seed,swap=False):
    w=getattr(net,"world",Belt)(seed,128,900000)
    last=t.zeros(w.n,dtype=t.long)
    h=None
    rows=[]
    for _ in range(128):
        w.arrive()
        for j in range(3):
            x=input_row(w.sense(j,swap),last)
            pred,h=net(x[:,None],h)
            scores=pred[:,0,:,0]+.97*pred[:,0,:,1]
            if getattr(net,"endpoint",False):
                scores=pred[:,0,:,1]
            last=scores.argmax(1)
            if j==1:
                glance=last==w.window
            w.act(j,last)
        rows.append(t.stack([w.visible,w.clear,glance,last==w.side,whole(w.store)],1))
    a,b,c,d,e=t.cat(rows).T
    out=dict(whole=float(e.mean()),meal=float(d.mean()))
    for k,mask in dict(hidden=(a==0)&(b==1),known=(a==1)&(b==1),
                       opaque=(a==0)&(b==0),both=(a==1)&(b==0)).items():
        out[k]=dict(n=int(mask.sum()),view=float(c[mask].mean()),meal=float(d[mask].mean()))
    return out


def gates(r):
    a,b=r["normal"],r["swap"]
    return dict(use=a["hidden"]["view"]>=.80,
                skip=max(a[k]["view"] for k in ("known","opaque"))<=.20,
                eat=min(a[k]["meal"] for k in ("hidden","known"))>=.85,
                whole=a["whole"]>=r.get("floor",.73),
                intervention=a["hidden"]["meal"]-b["hidden"]["meal"]>=.5 and
                             abs(a["known"]["meal"]-b["known"]["meal"])<=.10)


def run(seed,cls=Forecast,tag='e09e'):
    net=train(seed,cls)
    r=dict(seed=seed,normal=read(net,seed),swap=read(net,seed,True))
    r["floor"]=getattr(net,"floor",.73)
    r["gates"]=gates(r)
    print(seed,r["gates"],[round(r["normal"][k]["view"],3) for k in ("hidden","known","opaque")],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
