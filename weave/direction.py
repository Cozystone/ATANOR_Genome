"""WEAVE conditioned response with a linear trend and residual feature field."""
import torch as t
from torch import nn
from .neural import command_path


class Direction(nn.Module):
    def __init__(self,protected=True):
        super().__init__()
        self.protected = protected
        self.command = command_path(2)
        self.context = nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,32))
        self.edge = nn.Linear(32,8,bias=False)

    def encode(self,x):
        c,u = x.split((16,2),-1)
        z = self.context(c)
        def field(a):
            m = self.command(a)
            return self.edge((z+m+z*m).tanh())
        return field(u)-field(t.zeros_like(u))

    def forward(self,x,y,q):
        k,r = self.encode(x),self.encode(q)
        trend = 0.
        if self.protected:
            a,b = x[...,16:],q[...,16:]
            # Full rank on this benchmark by design.
            coeff = t.linalg.solve(a.mT@a,a.mT@t.cat((k,y),-1))
            proj,linear = coeff.split((8,16),-1)
            k,r,y = k-a@proj,r-b@proj,y-a@linear
            trend = b@linear
        eye = t.eye(8,device=x.device,dtype=x.dtype)
        return trend+r@t.linalg.solve(eye+k.mT@k,k.mT@y)

    def empty(self):
        """Normal equations for a single stream, no retained observation list."""
        p = self.edge.weight
        reg = t.eye(10,dtype=p.dtype,device=p.device)
        if self.protected:
            reg[:2,:2] = 0
        return reg,p.new_zeros(10,16)

    def design(self,x):
        u = x[...,16:]
        return t.cat((u if self.protected else t.zeros_like(u),self.encode(x)),-1)

    @t.no_grad()
    def write(self,state,x,y):
        row = self.design(x)
        state[0].add_(t.outer(row,row))
        state[1].add_(t.outer(row,y))

    @t.no_grad()
    def read(self,state,q):
        # Minimum-norm continuation if the commands have not spanned the plane.
        return self.design(q)@t.linalg.lstsq(*state,driver='gelsd').solution
