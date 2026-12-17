"""Matched one-write and full-window credit assignment, development only."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import torch as t
from atcu.core_trajectory import Trajectory
from .core_compare import model
from .core_life import check, test, world
from .core_gate import ROOT, stream
from .core_update import evaluate, trial
from .core_world import draw,step,finish


def build(kind,seed):
    c=model(kind)
    weights=t.load(f'runs/output_{kind}_{seed}.pt',weights_only=True)
    c.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('core.')})
    t.manual_seed(seed)
    return Trajectory(c)


def prepare(job):
    kind,seed,long=job
    t.set_num_threads(1)
    m=build(kind,seed)
    opt=t.optim.Adam(m.parameters())
    g,h=stream(120000+seed),stream(40000+seed)
    rows=[]
    for i in range(1025):
        if i%256==0:
            rows.append(evaluate(m,trial(h,1024)))
        if i==1024:
            break
        x,u=draw(g,64)
        u=u[:,:1]
        p=t.rand(8,8,generator=g)
        p[:,0]*=.25
        p=t.where(p<.125,-1.,1.).cumprod(1)
        y=step(x,u,p.reshape(-1,1)).reshape(8,8,2)
        pred,_=m.sequence(x.reshape(8,8,2),u.reshape(8,8),y,m.fast,long)
        loss=(pred-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    ok,details=check(m,stream(130000+seed))
    from .core_update import passed
    ok=ok and passed(rows[-1])
    t.save(m.state_dict(),f'runs/trajectory_{kind}_{seed}_{long}.pt')
    print(job,ok,round(rows[-1]['flip']['normal'],3),flush=True)
    return dict(ok=ok,history=rows,details=details)


def launch(stage):
    from .core_trajectory_run import life
    assert stage in ('prepare','life','controls','off')
    jobs=[(k,i,b) for i in range(1,7) for k in ('atcu','gru','mlp') for b in (True,False)]
    if stage=='life':
        pre=json.loads((ROOT/'trajectory_prepare.json').read_text())
        jobs=[(k,i,b) for k,i,b in jobs if any(sum(pre[str((k,j,arm))]['ok'] for j in range(1,7))>=5 for arm in (True,False))]
    if stage=='off':
        jobs=[(*j,False) for j in jobs]
    if stage=='controls':
        jobs=[j for j in jobs if j[0]!='atcu']
    with ProcessPoolExecutor(6) as pool:
        out=dict(zip(map(str,jobs),pool.map(prepare if stage=='prepare' else life,jobs)))
    (ROOT/f'trajectory_{stage}.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    launch(sys.argv[1])
