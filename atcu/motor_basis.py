"""Reuse a learned response basis across states, learning coefficients online."""
import torch as t
from torch import nn
from .direct import Mixture


class MotorBasis(nn.Module):
    def __init__(self,base,burst,rule):
        super().__init__()
        self.base=base
        self.span=Mixture(None,burst.size(-1))
        self.span.calibrate(burst.double())
        self.power=rule.power
        self.ridge=rule.root.square().item()
        self.register_buffer("coeff",t.eye(len(base.u),dtype=t.double))

    def options(self,h):
        a=t.arange(len(self.coeff),device=h.device).expand(*h.shape[:-1],-1)
        return self.base(h.unsqueeze(-2).expand(*a.shape,h.size(-1)),a)

    def forward(self,h,a):
        return (self.coeff[a].to(h).unsqueeze(-2)@self.options(h)).squeeze(-2)

    @t.no_grad()
    def observe(self,before,action,after):
        self.span.observe(before.double(),before.new_zeros(()).double())
        q=self.span.q
        pred=self.options(before.mean(0)).double()
        residual=(after.mean(0).double()-self.coeff[action]@pred)@q
        basis=(pred-pred.mean(0))@q
        c=basis@basis.T
        scale=c.trace()
        if scale<=0:
            return
        lam,u=t.linalg.eigh(c/scale)
        gain=(lam.clamp_min(0)+self.ridge+t.finfo(c.dtype).eps)**self.power
        change=u@(gain*(u.T@(basis@residual)))/scale
        self.coeff[action]+=change-change.mean()
