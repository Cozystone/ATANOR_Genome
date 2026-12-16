"""Population of dual filters grown from sensory residuals."""
import torch as t
from torch.nn.functional import pad
from .pooled import Pooled


class Dual(Pooled):
    def __init__(self,rule,width):
        super().__init__(rule,width)
        self.filters = self.w.new_empty(0,0)
        self.out = self.w.new_empty(0)

    def tensors(self):
        return super().tensors()+(self.filters,self.out)

    def activation(self,x):
        r = ((x@self.q)@self.filters.T).square()
        return r/r.sum(-1,keepdim=True).clamp_min(t.finfo(r.dtype).eps)

    def predict(self,x):
        return self.activation(x)@self.out

    def observe(self,pair,y):
        old = self.q
        super().observe(pair,y)
        x = pair.mean(0)
        f = self.filters@(old.T@self.q)
        if old.size(1)<self.q.size(1):
            z = self.q.T@x
            f[:,-1] -= (f@z)/z[-1]
            f = pad(f,(0,0,0,1))
            f[-1,-1] = 1/z[-1]
            self.out = pad(self.out,(0,1))
        self.filters = f
        a = self.activation(x)
        if a@a>0:
            self.out += a*((y-a@self.out)/(a@a))
