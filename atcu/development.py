"""An exchangeable readout bank. Only training sees a future loss."""
import torch as t
from torch import nn


class Development(nn.Module):
    def __init__(self,width,seed):
        super().__init__()
        rng=t.Generator().manual_seed(seed+3200000)
        self.register_buffer('origin',t.linalg.qr(t.randn(width,width,generator=rng)).Q)
        self.turn=nn.Parameter(t.zeros(width,width))
        self.neuron=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1),nn.ReLU())

    def basis(self):
        a=self.turn-self.turn.T
        eye=t.eye(len(a),device=a.device,dtype=a.dtype)
        return self.origin@t.linalg.solve(eye+a,eye-a)

    def features(self,w,information):
        def relative(x):
            return x/x.mean(-1,keepdim=True).clamp_min(t.finfo(x.dtype).eps)
        energy=w.squeeze(-1).square()
        features=t.stack((relative(energy),relative(information),
                          energy,information),-1)
        return features

    def forward(self,w,information):
        return self.neuron(self.features(w,information))


class Shrinkage(Development):
    def __init__(self,width,seed):
        super().__init__(width,seed)
        self.neuron=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,2))

    def forward(self,w,information):
        f=self.features(w,information)
        g,c=nn.functional.softplus(self.neuron(f)).chunk(2,-1)
        size=f[...,:1].clamp_min(t.finfo(w.dtype).eps).sqrt()
        return (g-c/size).relu()


def factory(tag):
    return {'a':Development,'b':Development,'c':Shrinkage,'d':Relative}[tag]


class Relative(Shrinkage):
    def forward(self,w,information):
        f=self.features(w,information)
        g,c=self.neuron(f).chunk(2,-1)
        size=f[...,:1].clamp_min(t.finfo(w.dtype).eps).sqrt()
        return nn.functional.softplus(g)*(1-c.sigmoid()/size).relu()
