"""Incremental dual filters without matrix factorization."""
from math import log,sqrt
import torch as t
from torch.nn.functional import pad


class Direct:
    def __init__(self,rule,width):
        self.q=t.empty(width,0,dtype=t.double)
        self.bank=self.q.T.contiguous()
        self.out=self.q.new_empty(0)
        self.count=0
        self.energy=None

    def calibrate(self,burst):
        self.energy=float(burst.mean(1).var(0).sum())

    def tensors(self):
        return self.q,self.bank,self.out

    def activation(self,x):
        h=(x@self.bank.T).square()
        return h/h.sum(-1,keepdim=True).clamp_min(t.finfo(x.dtype).eps)

    def predict(self,x):
        return self.activation(x)@self.out

    def variance_factor(self,x):
        return 2

    def observe(self,pair,y):
        x=pair.mean(0)
        self.count+=1
        a=log(self.count+1)/len(x)
        limit=self.variance_factor(x)*self.energy*(1+2*sqrt(a)+2*a)
        r=x-self.q@(self.q.T@x)
        if self.q.size(1)<len(x) and r@r>limit:
            r=r-self.q@(self.q.T@r)
            if r.norm()>t.finfo(x.dtype).eps*len(x)*x.norm():
                self.q=t.cat((self.q,(r/r.norm())[:,None]),1)
                g=r/(r@x)
                self.bank=t.cat((self.bank-t.outer(self.bank@x,g),g[None]))
                self.out=pad(self.out,(0,1))
        h=self.activation(x)
        if h@h>0:
            self.out+=h*((y-h@self.out)/(h@h))


class Propagated(Direct):
    def variance_factor(self,x):
        b=self.bank@x
        return 1+float(b@b)

class Mixture(Direct):
    def variance_factor(self,x):
        h=self.activation(x)
        return 1+float(h@h)
