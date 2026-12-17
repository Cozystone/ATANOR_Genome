"""Batched fast-weight-only stress test. Algebraically compose output transforms."""
import torch as t
from .core_gate import stream
from .core_world import draw,finish
from .core_life import world


@t.no_grad()
def scan(models):
    n=3072
    paths=('AB','BA','M','ARA')
    init=[]
    for (_,seed),m in models.items():
        g=stream(100000+seed)
        x,u=draw(g,n)
        u=u[:,:1]
        a,b=world(x,u,'A'),world(x,u,'B')
        mask=t.rand(n,1,1,generator=g)<.5
        block=t.arange(n)[:,None,None]//1024
        y=t.stack([t.where(block==0,a,b),t.where(block==0,b,a),
                   t.where(mask,a,b),t.where(block==1,world(x,u,'R'),a)])
        init.append((m.signal(x,u)[1],m.direction,y))
    z,d,targets=[t.stack(items) for items in zip(*init)]
    change=t.eye(2).expand(len(models),len(paths),2,2).clone()
    track=[]
    for i in range(n):
        out=z[:,None,i]@change
        v=out@d[:,None]
        scale=((targets[:,:,i]-out)*v).sum(-1,keepdim=True)/v.square().sum(-1,keepdim=True).clamp_min(t.finfo(v.dtype).eps)
        change=change+scale*(change@d[:,None])
        if (i+1)%32==0:
            track.append(change)
    trace=t.stack(track,2)
    rows={}
    for ((name,seed),m),history in zip(models.items(),trace):
        q,v=draw(stream(110000+seed),128,True)
        truth=finish(world(q,v,'A'),v).argmax(1)
        z=m.signal(q,v)[1].reshape(-1,2)
        scores=m.score((z@history).reshape(len(paths),len(track),len(q),2,2))
        accuracy=(scores.argmax(-1)==truth).float().mean(-1)
        accuracy[3,32:64]=1-accuracy[3,32:64]
        # First three paths only run for two blocks.
        minima=[float(a[:96 if k=='ARA' else 64].min()) for k,a in zip(paths,accuracy)]
        rows[str((name,seed))]=dict(zip(paths,minima))
    return rows
