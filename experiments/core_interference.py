"""Post hoc diagnostic, no training intervention. Pair each fast write with its omission."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch as t
from atcu.core_v1 import OutputPlastic, Core
from .core_gate import ROOT, stream
from .core_life import draw, world, finish


def inspect(seed):
    t.set_num_threads(1)
    m=OutputPlastic(Core())
    m.load_state_dict(t.load(f'runs/output_atcu_{seed}.pt',weights_only=True))
    c=m.core.requires_grad_(True)
    g=stream(60000+seed)
    n=2048
    x,u=draw(g,n)
    u=u[:,:1]
    y=t.where(t.rand(n,1,1,generator=g)<.5,world(x,u,'A'),world(x,u,'B'))
    s=finish(y,u)
    q,v=draw(stream(80000+seed),128,True)
    target=world(q,v,'A')
    truth=finish(target,v).argmax(1)
    loss=lambda z:(m.score(z).argmax(1)!=truth).float().mean().item()
    rows=[]
    for i in range(n):
        item=[a[i:i+1] for a in (x,u,y,s)]
        with t.no_grad():
            d=m.change(*item)[0].T
            h,z=m.signal(item[0],item[1])
            after=m.forecast(item[0],item[1],d.T[None])
            local=((after-item[2]).square()-(z-item[2]).square()).mean().item()
        c.observe(*item)
        with t.no_grad():
            _,before=m.signal(q,v)
            c.read.weight.add_(d[:,:-1])
            c.read.bias.add_(d[:,-1])
            _,after=m.signal(q,v)
            rows.append([local,loss(after)-loss(before),d.norm().item()])
    a=t.tensor(rows)
    return dict(local_worse=int((a[:,0]>1e-6).sum()),harm=int((a[:,1]>.05).sum()),
                benefit=int((a[:,1]<-.05).sum()),worst=float(a[:,1].max()),
                max_norm=float(a[:,2].max()),median_norm=float(a[:,2].median()),
                terminal=1-loss(after))


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        out=list(pool.map(inspect,range(1,7)))
    print(out)
    (ROOT/'interference.json').write_text(json.dumps(out,indent=2))
