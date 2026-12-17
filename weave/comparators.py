"""Short-sequence reference comparators; not tuned/fused implementations."""
import math
import torch as t
from torch import nn
from torch.nn import functional as F


def tokens(x,y,q):
    a = t.cat((x,y,t.ones_like(x[...,:1])),-1)
    b = F.pad(q,(0,17))
    return a,b


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(35,17,batch_first=True)
        self.out = nn.Linear(17,16)

    def forward(self,x,y,q):
        a,b = tokens(x,y,q)
        _,s = self.cell(a)
        n,m,_ = b.shape
        h = s.repeat_interleave(m,dim=1)
        return self.out(self.cell(b.reshape(n*m,1,-1),h)[0].reshape(n,m,-1))


class Selective(nn.Module):
    """Mamba-1 mixer with explicit selective scan and independent query forks."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(35,14)
        self.inp = nn.Linear(14,56,bias=False)
        self.conv = nn.Conv1d(28,28,4,groups=28,padding=3)
        self.params = nn.Linear(28,19,bias=False)
        self.dt = nn.Linear(1,28)
        self.log_a = nn.Parameter(t.arange(1,10).float().log().repeat(28,1))
        self.skip = nn.Parameter(t.ones(28))
        self.proj = nn.Linear(28,14,bias=False)
        self.out = nn.Linear(14,16)
        with t.no_grad():
            step = t.empty(28).uniform_(math.log(.001),math.log(.1)).exp()
            self.dt.bias.copy_(step+t.log(-t.expm1(-step)))

    def forward(self,x,y,q):
        a,b = tokens(x,y,q)
        n = a.size(1)
        u,z = self.inp(self.embed(t.cat((a,b),1))).chunk(2,-1)
        past = u[:,:n]
        filtered = self.conv(past.transpose(1,2))[...,:n].transpose(1,2)
        w = self.conv.weight[:,0,:]
        history = (F.pad(past,(0,0,3,0))[:,-3:]*w[:,:3].T).sum(1)
        future = u[:,n:]*w[:,3]+history[:,None]+self.conv.bias
        v = F.silu(t.cat((filtered,future),1))
        dt,B,C = self.params(v).split((1,9,9),-1)
        delta = F.softplus(self.dt(dt))
        A = -self.log_a.exp()
        # Closed form of the diagonal scan to the last support token.
        d = delta[:,:n]
        suffix = d.flip(1).cumsum(1).flip(1)-d
        decay = (suffix[...,None]*A).exp()
        state = (decay*(d*v[:,:n])[...,None]*B[:,:n,None,:]).sum(1)
        step = delta[:,n:]
        now = state[:,None]*(step[...,None]*A).exp()+(step*v[:,n:])[...,None]*B[:,n:,None,:]
        out = (now*C[:,n:,None,:]).sum(-1)+self.skip*v[:,n:]
        return self.out(self.proj(out*F.silu(z[:,n:])))
