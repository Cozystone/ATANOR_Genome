import sys
from copy import deepcopy
from atcu.synapse import Synapse
from .materials import Materials,t
from .e11f import Context
from .learn11 import load,input_row,average


def parents(seed):
    base=load(seed)[1]
    ctx=Context()
    ctx.load_state_dict(t.load(f'runs/e11f_{seed}.pt',weights_only=True))
    return base,ctx


def fit(seed,cls=Synapse,tag='a'):
    base,ctx=parents(seed)
    layer=cls()
    slow=deepcopy(layer)
    opt=t.optim.Adam(layer.parameters())
    w=Materials(seed,64,1200000)
    a=w.bits()
    h=k=None
    g=t.Generator().manual_seed(seed+1500000)
    rev=t.zeros(16,dtype=t.bool)
    for step in range(1,1001):
        w.sample(2)
        tab=[]
        for j in range(48):
            if j%3==0:
                w.arrive()
                w.texture[:16]=0
                if getattr(cls,'switch',False):
                    rev=rev^(t.rand(16,generator=g)<1/64)
                w.reverse[:16]=rev
            x=input_row(w.sense(j%3),a)
            a=w.bits()
            tab.append((x,w.skin(),a,w.act(j%3,a)))
        x,skin,act,y=[t.stack(r,1) for r in zip(*tab)]
        with t.no_grad():
            p,h=base(x,h)
            q,k=ctx(x,p,act,y,k)
        z=layer.encode(x,skin,p,q)
        out=layer(z,p,q,act,y)
        near,far=out.gather(2,act[:,:,None,None].expand(-1,-1,1,2)).squeeze(2).unbind(-1)
        loss=(near-y).square().mean()+(far[:,:-1]-out.detach()[:,1:,:,0].amax(-1)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        average(slow,layer,step)
    t.save(slow.state_dict(),f'runs/e12{tag}_{seed}.pt')


if __name__=='__main__':
    fit(int(sys.argv[1]))
