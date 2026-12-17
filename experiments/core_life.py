"""Continual stream. The evaluator owns all branches."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch as t
from .core_gate import ROOT, rate, stream, passed as first
from .core_world import draw, step, finish
from .core_update import load, trial, passed as second
from atcu.core_v1 import Core


def world(x,u,k):
    if k=='B':
        return step(x,u,(.8*x[:,:1]+.6*x[:,1:]).abs())
    return step(x,u,-1 if k=='R' else 1)


@t.no_grad()
def test(m,g):
    x,u,q,v=trial(g,1024)
    out={}
    for k in 'ABR':
        y=world(x,u,k)
        truth=finish(world(q,v,k),v)
        delta=m.change(x,u,y,finish(y,u))
        out[k]=rate(m.core.values(q,v),truth)
        out[k+'1']=rate(m.score(m.forecast(q,v,delta)),truth)
    return out


@t.no_grad()
def check(m,g):
    from .core_update import evaluate
    out=evaluate(m,trial(g,1024))
    ok=second(out)
    if not m.core.direct:
        x,u=draw(g,512,True)
        y=step(x,u)
        s=finish(y,u)
        z=m.core.read(m.core.features(x,u))
        scores={k:rate(m.score(p),s) for k,p in
                dict(normal=z,exchange=z.roll(512,0),block=z*0,actual=y).items()}
        for k,p in dict(mse=z,copy=x[:,None],shuffle=z.flip(1)).items():
            scores[k]=(p-y).square().mean().item()
        ok=ok and first(scores)
        out['mediation']=scores
    return ok,out


def fresh(seed,direct,k,factory=None):
    t.manual_seed(seed)
    c=Core(direct=direct) if factory is None else factory()
    g=stream(10000+seed)
    x,u=draw(g,1024)
    u=u[:,:1]
    y=world(x,u,k)
    s=finish(y,u)
    for j in range(len(x)):
        c.observe(*(a[j:j+1] for a in (x,u,y,s)))
    q,v=draw(stream(50000+seed),512,True)
    return rate(c.values(q,v),finish(world(q,v,k),v))


def run(seed,direct,path,ref,frozen=False,model=None,slow=True,freeze_head=False):
    m=load(seed,direct) if model is None else model
    if model is None: m.load_state_dict(t.load(f'runs/plastic_{direct}_{seed}.pt',weights_only=True))
    c=m.core.requires_grad_(True)
    if frozen:
        c.sense.requires_grad_(False)
        c.motor.requires_grad_(False)
    if freeze_head:
        c.read.requires_grad_(False)
    g,h=stream(60000+seed),stream(70000+seed)
    history=[test(m,h)]
    old={}
    ok=min(ref.values())>=.8
    suffix='1' if 'R' in path else ''
    for name in path:
        n=2048 if name=='M' else 1024
        x,u=draw(g,n)
        u=u[:,:1]
        y=(t.where(t.rand(n,1,1,generator=g)<.5,world(x,u,'A'),world(x,u,'B'))
           if name=='M' else world(x,u,name))
        s=finish(y,u)
        for i in range(n):
            item=[a[i:i+1] for a in (x,u,y,s)]
            with t.no_grad():
                d=m.change(*item)[0].T
            if slow:
                c.observe(*item)
            with t.no_grad():
                layer=c.body if direct else c.read
                if model is None:
                    layer.weight.add_(d)
                else:
                    layer.weight.add_(d[:,:-1])
                    layer.bias.add_(d[:,-1])
            if (i+1)%(n//4)==0:
                row=test(m,h)
                history.append(row)
                if not all(t.isfinite(p).all() for p in c.parameters()):
                    return dict(ok=False,history=history,error='nonfinite')
                for k,r in old.items():
                    ok=ok and row[k+suffix]>=r-.05
                if name=='M':
                    ok=ok and all(row[k]>=ref[k]-.05 for k in 'AB')
        for k in ('AB' if name=='M' else name):
            ok=ok and row[k+suffix]>=ref[k]*.95
            old[k]=row[k+suffix]
    retained,details=check(m,h)
    return dict(ok=ok and retained,stream=ok,history=history,retained=details)


def worker(job):
    seed,direct=job
    t.set_num_threads(1)
    ref={k:fresh(seed,direct,k) for k in 'ABR'}
    out={'ref':ref}
    for path in ('AB','BA','M','ARA'):
        row=run(seed,direct,path,ref)
        out[path]=row
        print(seed,direct,path,row['ok'],row.get('stream'),row['history'][-1],flush=True)
    return out


if __name__=='__main__':
    jobs=[(s,d) for s in range(1,7) for d in (False,True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out={str(j):r for j,r in zip(jobs,pool.map(worker,jobs))}
    (ROOT/'gate3.json').write_text(json.dumps(out,indent=2))
