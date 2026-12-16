"""Reorient the active subspace with each repeat."""
import torch as t
from torch.nn.functional import pad
from .develop import Develop


class Track(Develop):
    def observe(self,pair,y):
        q,c = self.q,self.c
        super().observe(pair,y)
        if self.q.size(1)!=q.size(1) or not q.size(1):
            return
        x = pair.mean(0)
        r = x-q@(q.T@x)
        r = r-q@(q.T@r)
        if r.norm()<=t.finfo(x.dtype).eps*len(x)*x.norm():
            return
        a = t.cat((q,(r/r.norm())[:,None]),1)
        z = a.T@x
        lam,u = t.linalg.eigh(pad(c[0],(0,1,0,1))+t.outer(z,z))
        self.q = a@u[:,1:]
        self.c = t.diag(lam[1:])[None]
        self.w = self.q@(self.q.T@self.w)
