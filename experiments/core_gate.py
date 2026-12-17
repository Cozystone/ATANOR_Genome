"""Development only. Run from repository root."""
import json
from pathlib import Path
import torch as t
from atcu.core_v1 import Core
from .core_world import draw, step, finish, preflight

ROOT=Path("results/core_v1")


def stream(seed):
    return t.Generator().manual_seed(seed)


def rate(values,s):
    return (values.argmax(1)==s.argmax(1)).float().mean().item()


@t.no_grad()
def audit(models,g):
    x,u=draw(g,512,True)
    y=step(x,u)
    s=finish(y,u)
    c=models['normal']
    z=c.read(c.features(x,u))
    scores={k:m.values(x,u) for k,m in models.items()}
    for k,p in dict(exchange=z.roll(512,0),block=t.zeros_like(z),actual=y).items():
        scores[k]=c.whole(c.logits(p))
    out={k:rate(v,s) for k,v in scores.items()}
    for k,p in dict(mse=z,copy=x[:,None],shuffle=z.flip(1)).items():
        out[k]=(p-y).square().mean().item()
    out['whole_gain']=.6*(out['normal']-out['direct'])
    return out


def passed(d):
    a=d['normal']
    return (a>=.8 and d['actual']>=a-.02 and
            a-max(d['exchange'],d['block'])>=.1 and d['mse']<min(d['copy'],d['shuffle']))


def grow(seed):
    models={}
    for k in ('normal','direct','dense'):
        t.manual_seed(seed)
        models[k]=Core(direct=k=='direct',dense=k=='dense')
    g=stream(10000+seed)
    test=stream(20000+seed)
    rows=[audit(models,test)]
    for i in range(1024):
        x,actions=draw(g,1)
        u=actions[:,:1]
        y=step(x,u)
        s=finish(y,actions[:,1:])
        for m in models.values():
            m.observe(x.clone(),u.clone(),y.clone(),s.clone())
        if (i+1)%256==0:
            rows.append(audit(models,test))
    Path('runs').mkdir(exist_ok=True)
    t.save(models['normal'].state_dict(),f'runs/core_{seed}.pt')
    t.save(models['direct'].state_dict(),f'runs/direct_{seed}.pt')
    return rows


if __name__=='__main__':
    t.set_num_threads(1)
    out={'world':preflight(),'seeds':{}}
    for seed in range(1,7):
        rows=grow(seed)
        out['seeds'][seed]=rows
        print(seed,passed(rows[-1]),{k:round(v,4) for k,v in rows[-1].items()},flush=True)
    (ROOT/'gate1.json').write_text(json.dumps(out,indent=2))

