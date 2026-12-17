"""Two-step forecast. No world imports or evaluator state."""
import torch as t
from torch import nn
from .cell import transition


class Core(nn.Module):
    def __init__(self, direct=False, dense=False):
        super().__init__()
        self.direct=direct
        self.sense=nn.Sequential(nn.Linear(2,16),nn.Tanh())
        self.motor=nn.Linear(1,48)
        self.read=nn.Linear(16,2)
        self.body=nn.Linear(16,1)
        self.dense=nn.Linear(32,16) if dense else None
        self.opt=t.optim.Adam(self.parameters())

    def features(self,x,u):
        h=self.sense(x).unsqueeze(1).expand(-1,u.size(1),-1)
        a,b,c=self.motor(u.unsqueeze(-1)).chunk(3,-1)
        if self.dense is not None:
            return self.dense(t.cat([h,a],-1)).tanh()
        return transition(h,a,b,c)

    def logits(self,y):
        return self.body(self.sense(y)).squeeze(-1)

    @staticmethod
    def whole(logit):
        p=logit.sigmoid()
        return (1-p)*(1-(1-.2)**2)+p*(1-(1-.8)**2)

    def values(self,x,u):
        h=self.features(x,u)
        return self.whole(self.body(h).squeeze(-1) if self.direct else self.logits(self.read(h)))

    def observe(self,x,u,y,s):
        h=self.features(x,u)
        if self.direct:
            z=self.body(h).squeeze(-1)
            loss=0
        else:
            loss=(self.read(h)-y).square().mean()
            z=self.logits(y)
        loss=loss+nn.functional.binary_cross_entropy_with_logits(z,(s-.2)/.6)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


class Plastic(nn.Module):
    """A learned metric on readout gradients, shared across encounters."""
    def __init__(self, core):
        super().__init__()
        self.core=core.requires_grad_(False)
        self.direction=nn.Parameter(t.randn(16,1 if core.direct else 2)/4)

    def signal(self,x,u):
        h=self.core.features(x,u)
        z=self.core.body(h) if self.core.direct else self.core.read(h)
        return h,z

    def change(self,x,u,y,s,fixed=False):
        h,z=self.signal(x,u)
        error=((s.unsqueeze(-1)-.2)/.6-z.sigmoid()) if self.core.direct else y-z
        grad=h.transpose(1,2)@error
        if fixed:
            return grad/h.square().sum(-1,keepdim=True).clamp_min(t.finfo(h.dtype).eps)
        d=self.direction
        return (grad*d).sum((1,2),keepdim=True)*d

    def forecast(self,x,u,change):
        h,z=self.signal(x,u)
        return z+h@change

    def loss(self,z,y,s):
        if self.core.direct:
            return nn.functional.binary_cross_entropy_with_logits(z.squeeze(-1),(s-.2)/.6)
        return (z-y).square().mean()

    def score(self,z):
        return self.core.whole(z.squeeze(-1) if self.core.direct else self.core.logits(z))



class Standard(Core):
    def __init__(self, kind):
        nn.Module.__init__(self)
        self.direct=False
        self.kind=kind
        w=6 if kind=='gru' else 10
        self.sense=nn.Sequential(nn.Linear(2,w),nn.Tanh())
        self.motor=nn.GRUCell(1,w) if kind=='gru' else nn.Sequential(nn.Linear(w+1,w),nn.Tanh())
        self.read=nn.Linear(w,2)
        self.body=nn.Linear(w,1)
        self.opt=t.optim.Adam(self.parameters())

    def features(self,x,u):
        h=self.sense(x).unsqueeze(1).expand(-1,u.size(1),-1)
        if self.kind=='gru':
            return self.motor(u.reshape(-1,1),h.reshape(u.numel(),-1)).reshape(*u.shape,-1)
        return self.motor(t.cat([h,u.unsqueeze(-1)],-1))


class OutputPlastic(Plastic):
    def __init__(self, core):
        nn.Module.__init__(self)
        self.core=core.requires_grad_(False)
        self.direction=nn.Parameter(t.randn(2,2))

    def change(self,x,u,y,s,fixed=False):
        if fixed:
            update=super().change(x,u,y,s,True)
            return t.cat([update,t.zeros_like(update[:,:1])],1)
        _,z=self.signal(x,u)
        v=z@self.direction
        scale=((y-z)*v).sum(-1,keepdim=True)/v.square().sum(-1,keepdim=True).clamp_min(t.finfo(v.dtype).eps)
        head=self.core.read
        affine=t.cat([head.weight.T,head.bias[None]],0)
        return scale*(affine@self.direction)

    def forecast(self,x,u,change):
        h,z=self.signal(x,u)
        return z+h@change[:,:-1]+change[:,-1:]

