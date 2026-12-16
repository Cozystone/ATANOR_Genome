from pathlib import Path
import json
import torch as t
from .e07g import Conjunction,nmse,fast,train,Modulated
from .e07b import probe,ok


def gates_h(row):
    reads=row["reads"]
    return dict(online=all(v["learned"]<=.05 and
                           10*v["learned"]<=min(v[k] for k in ("raw","random","shuffled"))
                           for v in reads),
                retained=all(ok(r) and r["held"]<=p[-1]["held"]+.05
                             for r,p in zip(row["end"],row["phases"])))


def extend(m,w,opt,row):
    g=t.Generator().manual_seed(w.seed+700000)
    effect=t.linalg.qr(t.randn(12,8,generator=g)).Q
    x,_,_,z=w.test()
    y=z[:,:12]@effect
    rnd=t.randn(128,16,generator=g)
    rule=fast(62101+(w.seed-70701)%3)
    initial=m.project.weight.detach().clone()
    states={}
    row["reads"]=[]
    for j in range(1,513):
        a,b=w.batch()
        loss=(m(a)-b).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():
            p=m.project.weight.T
            if j<=32:
                latent=w.latent(2,g,False)
                v,_=w.render(latent,g)
                for k,h in (("learned",v[0]@p),("raw",v[0]),("random",v[0]@rnd),("shuffled",v[0]@p)):
                    inp=h.double().expand(8,-1)
                    if k not in states:
                        states[k]=rule.blank(inp)
                    target=latent[int(k=="shuffled"),:12]@effect
                    states[k]=rule.observe(states[k],inp,target.double())
            if j in (32,128,512):
                read=dict(step=j,drift=float((p.T-initial).norm()/initial.norm()))
                for k,h in (("learned",x@p),("raw",x),("random",x@rnd),("shuffled",x@p)):
                    read[k]=nmse(h.double()@states[k][0].T,y.double())
                row["reads"].append(read)
    row["end"]=[]
    for w.n in (6,9,12):
        row["end"].append(probe(m,w))
    row["gates"].update(gates_h(row))


def run(seed,tag="e07h"):
    t.set_num_threads(1)
    r=train(seed,Modulated,Conjunction,continuation=extend)
    print(seed,r["gates"],[round(a["learned"],4) for a in r["reads"]])
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
