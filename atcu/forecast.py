import torch as t
from torch import nn


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.GRU(14,64,batch_first=True)
        self.read=nn.Linear(64,4)

    def forward(self,x,h):
        z,h=self.core(x,h)
        return self.read(z).reshape(*x.shape[:-1],2,2),h


class Modulated(Forecast):
    def __init__(self):
        super().__init__()
        self.mix=nn.Linear(64,128)

    def forward(self,x,h):
        z,h=self.core(x,h)
        u,v=self.mix(z).tanh().chunk(2,-1)
        return self.read(u*(1+v)).reshape(*x.shape[:-1],2,2),h


class Deep(Modulated):
    def __init__(self):
        super().__init__()
        self.again=nn.Linear(64,128)

    def forward(self,x,h):
        z,h=self.core(x,h)
        for layer in (self.mix,self.again):
            u,v=layer(z).tanh().chunk(2,-1)
            z=u*(1+v)
        return self.read(z).reshape(*x.shape[:-1],2,2),h
