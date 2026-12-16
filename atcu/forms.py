"""Distributed quadratic readout with an independently fitted normalizer."""
import torch as t
from .pooled import Pooled


class Forms(Pooled):
    def __init__(self,rule,width):
        super().__init__(rule,width)
        self.forms = self.w.new_zeros(2,0,0)

    def tensors(self):
        return super().tensors()+(self.forms,)

    def predict(self,x):
        z = x@self.q
        num,den = [((z@a)*z).sum(-1) for a in self.forms]
        return num/den.clamp_min(t.finfo(z.dtype).eps)

    def observe(self,pair,y):
        old = self.q
        # Extract the E03-E update direction with zero initial weights.
        self.w.zero_()
        super().observe(pair,t.ones_like(y))
        if not self.q.size(1):
            return
        move = old.T@self.q
        a = move.T@self.forms@move
        z = self.q.T@pair.mean(0)
        g = self.q.T@self.w
        if getattr(self, "exact_growth", False) and len(g)>old.size(1):
            g = t.zeros_like(g)
            g[-1] = 1
        elif getattr(self, "reuse", False):
            g = a[1]@z
        if g@z==0:
            self.forms=a
            return
        g = g/(g@z)
        self.fit(a,z,g,y)

    def fit(self,a,z,g,y):
        error = t.stack((y,t.ones_like(y)))-((a@z)*z).sum(-1)
        self.forms = a+error[:,None,None]*t.outer(g,g)


class Tangent(Forms):
    def fit(self,a,z,g,y):
        p = t.eye(len(z),dtype=z.dtype,device=z.device)-t.outer(z,g)
        target = t.stack((y,t.ones_like(y)))
        self.forms = p.T@a@p + target[:,None,None]*t.outer(g,g)


class OrthogonalBirth(Tangent):
    exact_growth = True


class Reuse(OrthogonalBirth):
    reuse = True
