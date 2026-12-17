"""Compare only the transition. Use the same sensory learner and outcome samples."""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import torch as t
from atcu.core_v1 import Core, Standard, OutputPlastic
from .core_gate import ROOT, audit, stream, passed as first
from .core_update import trial, evaluate, passed as second
from .core_world import draw, step, finish
from .core_life import fresh,run


def model(kind):
    return Core() if kind=='atcu' else Standard(kind)


def prepare(job):
    kind,seed=job
    t.set_num_threads(1)
    t.manual_seed(seed)
    c=model(kind)
    g,test=stream(10000+seed),stream(20000+seed)
    one=[]
    for i in range(1025):
        if i%256==0:
            one.append(audit(dict(normal=c,direct=c),test))
            del one[-1]['direct'],one[-1]['whole_gain']
        if i==1024:
            break
        x,u=draw(g,1)
        u=u[:,:1]
        y=step(x,u)
        c.observe(x,u,y,finish(y,u))
    if kind=='atcu':
        for k,v in t.load(f'runs/core_{seed}.pt',weights_only=True).items():
            assert t.equal(c.state_dict()[k],v)
    t.manual_seed(seed)
    m=OutputPlastic(c)
    opt=t.optim.Adam([m.direction])
    g,test=stream(30000+seed),stream(40000+seed)
    two=[]
    for i in range(1025):
        if i%256==0:
            two.append(evaluate(m,trial(test,1024)))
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
    ok=first(one[-1]) and second(two[-1])
    print(kind,seed,ok,one[-1]['normal'],two[-1]['flip']['normal'],two[-1]['same']['normal'],flush=True)
    t.save(m.state_dict(),f'runs/output_{kind}_{seed}.pt')
    return dict(params=sum(p.numel() for p in c.parameters()),one=one,two=two,ok=ok)


def life(job):
    kind,seed=job
    t.set_num_threads(1)
    ref={k:fresh(seed,False,k,lambda:model(kind)) for k in 'ABR'}
    m=OutputPlastic(model(kind))
    m.load_state_dict(t.load(f'runs/output_{kind}_{seed}.pt',weights_only=True))
    out={'ref':ref}
    for path in ('AB','BA','M','ARA'):
        out[path]=run(seed,False,path,ref,model=copy.deepcopy(m))
    out['ok']=all(out[k]['ok'] for k in ('AB','BA','M','ARA'))
    print(job,out['ok'],flush=True)
    return out


if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('prepare','life')
    jobs=[(k,i) for i in range(1,7) for k in ('atcu','gru','mlp')]
    if stage=='life':
        initial=json.loads((ROOT/'prepare.json').read_text())
        assert sum(initial[str(('atcu',i))]['ok'] for i in range(1,7))>=5
    with ProcessPoolExecutor(6) as pool:
        rows=dict(zip(map(str,jobs),pool.map(prepare if stage=='prepare' else life,jobs)))
    (ROOT/f'{stage}.json').write_text(json.dumps(rows,indent=2))
