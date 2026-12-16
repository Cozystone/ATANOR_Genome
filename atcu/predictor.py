"""No world semantics in the predictor."""
import torch as t
from torch import nn


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(128,16,bias=False)
        self.head=nn.Sequential(nn.Linear(16,64),nn.Tanh(),nn.Linear(64,8))

    def forward(self,x):
        return self.head(self.project(x))


class Anchored(Predictor):
    def __init__(self):
        super().__init__()
        self.head[2].register_parameter("bias",None)

    def forward(self,x):
        layer,act,out=self.head
        return out(act(layer(self.project(x)))-act(layer.bias))


class Modulated(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(128,16,bias=False)
        self.mix=nn.Linear(16,128,bias=False)
        self.out=nn.Linear(64,8,bias=False)

    def forward(self,x):
        u,v=self.mix(self.project(x)).tanh().chunk(2,-1)
        return self.out(u*(1+v))
