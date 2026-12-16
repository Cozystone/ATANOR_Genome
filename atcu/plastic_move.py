"""An online residual synapse inside the same recurrent motor pathway."""
import torch as t
from torch import nn
from torch.nn.functional import pad
from .direct import Mixture


class PlasticMove(nn.Module):
    def __init__(self,base,burst,rule):
        super().__init__()
        self.base=base
        d=burst.size(-1)
        self.span=Mixture(None,d)
        self.span.calibrate(burst.double())
        self.power=rule.power
        self.ridge=rule.root.square().item()
        self.register_buffer("c",t.zeros(len(base.u),0,0,dtype=t.double))
        self.register_buffer("w",t.zeros(len(base.u),0,d,dtype=t.double))

    def forward(self,h,a):
        pred=self.base(h,a)
        if self.w.size(1)==0:
            return pred
        z=h.double()@self.span.q
        return pred+((z.unsqueeze(-2)@self.w[a]).squeeze(-2)).to(h)

    @t.no_grad()
    def observe(self,before,action,after):
        x=before.mean(0)
        error=after.mean(0)-self(x,action)
        self.span.observe(before.double(),x.new_zeros(()).double())
        if self.span.q.size(1)>self.w.size(1):
            self.w=pad(self.w,(0,0,0,1))
            self.c=pad(self.c,(0,1,0,1))
        z=x.double()@self.span.q
        if not z.numel() or z@z==0:
            return
        self.c[action]+=t.outer(z,z)
        c=self.c[action]
        lam,u=t.linalg.eigh(c/c.trace())
        g=u@((lam.clamp_min(0)+self.ridge+t.finfo(z.dtype).eps)**self.power*(u.T@z))
        self.w[action]+=t.outer(g/(z@g),error.double())
