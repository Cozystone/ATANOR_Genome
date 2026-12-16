"""Reduce future body forecast error, without a target for changing beliefs."""
from torch import nn
from .e10 import t, input_row, deepcopy, Path, json, whole, Accumulate
from .tide import Tide, plan
from .conflict import Conflict
from .e09n import average


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.GRU(21,32,batch_first=True)
        self.out=nn.Sequential(nn.Linear(32+14+4,64),nn.Tanh(),nn.Linear(64,4))

    def forward(self,x,p,a,y,h):
        z=t.cat((x,p.flatten(-2),t.nn.functional.one_hot(a,2).float(),y[...,None]),-1)
        state,h1=self.core(z,h)
        start=t.zeros_like(state[:,:1]) if h is None else h.transpose(0,1)
        prior=t.cat((start,state[:,:-1]),1)
        return self.predict(x,p,prior),h1

    def predict(self,x,p,prior):
        return p+self.out(t.cat((prior,x,p.flatten(-2)),-1)).reshape_as(p)


def load(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    f,s,o,w,h,a=t.load(f'runs/base_{seed}.pt',weights_only=False)
    w.__class__=Tide
    return f,s,o,w,h,a


def fit(seed,base,cls=Correction,tag='b'):
    w=Tide(seed,64,400000)
    if getattr(cls,'mixed',False):
        w=Tide(seed,32,400000)
        b=Conflict(seed,32,500000)
    net=cls()
    avg=deepcopy(net)
    opt=t.optim.Adam(net.parameters())
    h=k=None
    a=w.bits()
    if getattr(cls,'mixed',False):
        a=t.cat((a,b.bits()))
    rev=w.bits().bool()
    for step in range(1,1001):
        xs,acts,ys=[],[],[]
        for j in range(36):
            if j%3==0:
                w.arrive()
                rev=rev^(t.rand(w.n,generator=w.g)<1/64)
                w.reverse=rev
            if getattr(cls,'mixed',False):
                if j%3==0:
                    b.arrive()
                xs.append(input_row(t.cat((w.sense(j%3),b.sense(j%3))),a))
                a=t.cat((w.bits(),b.bits()))
                acts.append(a)
                ys.append(t.cat((w.act(j%3,a[:32]),b.act(j%3,a[32:]))))
                continue
            xs.append(input_row(w.sense(j%3),a))
            a=w.bits()
            acts.append(a)
            ys.append(w.act(j%3,a))
        x,actions,y=[t.stack(v,1) for v in (xs,acts,ys)]
        with t.no_grad():
            p,h=base(x,h)
        q,k=net(x,p,actions,y,k)
        k=k.detach()
        near,far=q.gather(2,actions[:,:,None,None].expand(-1,-1,1,2)).squeeze(2).unbind(-1)
        loss=(near-y).square().mean()+(far[:,:-1]-q.detach()[:,1:,:,0].amax(-1)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        average(avg,net,step)
    t.save(avg.state_dict(),f'runs/e11{tag}_{seed}.pt')


if __name__=='__main__':
    import sys
    seed=int(sys.argv[1])
    fit(seed,load(seed)[1])
