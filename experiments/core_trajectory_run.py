"""Continuous development, identical evaluator and stream to core_life."""
import json
import torch as t
from .core_life import ROOT, stream, test, world, check, draw, finish


def run(m,seed,long,path,ref,slow=True):
    g,h=stream(60000+seed),stream(70000+seed)
    history=[test(m,h)]
    old={}
    ok=min(ref.values())>=.8
    suffix='1' if 'R' in path else ''
    opt=t.optim.Adam(m.requires_grad_(True).parameters())
    for name in path:
        n=2048 if name=='M' else 1024
        x,u=draw(g,n)
        u=u[:,:1]
        y=(t.where(t.rand(n,1,1,generator=g)<.5,world(x,u,'A'),world(x,u,'B'))
           if name=='M' else world(x,u,name))
        s=finish(y,u)
        for i in range(0,n,8):
            a,b,target,store=[item[i:i+8].reshape(1,8,-1) for item in (x,u,y,s)]
            pred,f=m.sequence(a,b.squeeze(-1),target,m.fast,long)
            loss=(target-pred).square().mean()+t.nn.functional.binary_cross_entropy_with_logits(
                m.base.logits(target),(store.squeeze(-1)-.2)/.6)
            opt.zero_grad()
            loss.backward()
            if slow:
                opt.step()
            m.fast.copy_(f)
            if (i+8)%(n//4)==0:
                row=test(m,h)
                history.append(row)
                if not all(t.isfinite(p).all() for p in m.state_dict().values()):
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


def life(job):
    from .core_trajectory import build
    kind,seed,long=job[:3]
    t.set_num_threads(1)
    ref=json.loads((ROOT/'life.json').read_text())[str((kind,seed))]['ref']
    state=t.load(f'runs/trajectory_{kind}_{seed}_{long}.pt',weights_only=True)
    out={'ref':ref}
    for path in ('AB','BA','M','ARA'):
        m=build(kind,seed)
        m.load_state_dict(state)
        out[path]=run(m,seed,long,path,ref,slow=len(job)==3)
    out['ok']=all(out[k]['ok'] for k in ('AB','BA','M','ARA'))
    print(job,[out[k]['ok'] for k in ('AB','BA','M','ARA')],flush=True)
    return out
