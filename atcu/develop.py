"""Streaming active directions from paired noisy sensory exposures."""
from math import log
import torch as t
from torch.nn.functional import pad


class Develop:
    def __init__(self, rule, width):
        self.rule = rule
        self.q = t.empty(width,0,dtype=t.double)
        self.w = t.zeros(width,dtype=t.double)
        self.c = t.empty(1,0,0,dtype=t.double)

    def tensors(self):
        return self.q,self.w,self.c

    def budget(self,delta):
        return log(len(delta))*(delta@delta)

    def observe(self,pair,y):
        x = pair.mean(0)
        delta = (pair[0]-pair[1])/2
        q = self.q
        r = x-q@(q.T@x)
        if q.size(1)<len(x) and r@r > self.budget(delta):
            r = r-q@(q.T@r)
            if r.norm()>t.finfo(x.dtype).eps*len(x)*x.norm():
                q = self.q = t.cat((q,(r/r.norm())[:,None]),1)
                self.c = pad(self.c,(0,1,0,1))
        z = q.T@x
        if z.numel() and z@z>0:
            w,self.c = self.rule.observe(((q.T@self.w)[None],self.c),z[None],y[None])
            self.w = q@w[0]
