"""One-exposure intervention. Gate 1 must have generated the checkpoints."""
import json
import torch as t
from atcu.core_v1 import Core, Plastic
from .core_gate import ROOT, rate, stream
from .core_world import draw, step, finish


def load(seed,direct=False):
    c=Core(direct=direct)
    path='direct' if direct else 'core'
    c.load_state_dict(t.load(f'runs/{path}_{seed}.pt',weights_only=True))
    return Plastic(c)


def trial(g,n):
    x,u=draw(g,n)
    q,v=draw(g,n)
    return x,u[:,:1],q,v


@t.no_grad()
def evaluate(m,data):
    x,u,q,v=data
    out={}
    for name,p in [('same',1),('flip',-1)]:
        y=step(x,u,p)
        s=finish(y,u)
        truth=finish(step(q,v,p),v)
        change=m.change(x,u,y,s)
        controls=dict(normal=change,frozen=change*0,negative=-change,fixed=m.change(x,u,y,s,True))
        out[name]={k:rate(m.score(m.forecast(q,v,c)),truth) for k,c in controls.items()}
    return out


def train(seed,direct):
    t.manual_seed(seed)
    m=load(seed,direct)
    opt=t.optim.Adam([m.direction])
    g,test=stream(30000+seed),stream(40000+seed)
    rows=[]
    for i in range(1025):
        if i%256==0:
            rows.append(evaluate(m,trial(test,1024)))
        if i==1024:
            break
        x,u,q,v=trial(g,32)
        v=v[:,:1]
        p=2*t.randint(2,u.shape,generator=g)-1
        y=step(x,u,p)
        target=step(q,v,p)
        z=m.forecast(q,v,m.change(x,u,y,finish(y,u)))
        loss=m.loss(z,target,finish(target,v))
        opt.zero_grad()
        loss.backward()
        opt.step()
    t.save(m.state_dict(),f'runs/plastic_{direct}_{seed}.pt')
    return rows


def passed(row):
    f,s=row['flip'],row['same']
    return (f['normal']>=max(.8,f['frozen']+.1) and f['normal']>f['fixed']
            and s['normal']>=s['frozen']-.02)


if __name__=='__main__':
    t.set_num_threads(1)
    out={}
    for seed in range(1,7):
        out[seed]={k:train(seed,k=='direct') for k in ('sensory','direct')}
        a,b=[v[-1] for v in out[seed].values()]
        print(seed,passed(a),a,b['flip']['normal'],flush=True)
    (ROOT/'gate2.json').write_text(json.dumps(out,indent=2))
