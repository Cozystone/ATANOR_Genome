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


class Centered(nn.Module):
    def __init__(self):
        super().__init__()
        self.common=nn.Linear(64,2)
        self.difference=nn.Linear(64,4)

    def forward(self,x):
        a=self.difference(x).unflatten(-1,(2,2))
        return (self.common(x).unsqueeze(-2)+a-a.mean(-2,keepdim=True)).flatten(-2)


class Contrast(Deep):
    def __init__(self):
        super().__init__()
        self.read=Centered()


class Temporal(Deep):
    def __init__(self):
        super().__init__()
        self.previous=nn.Linear(64,64,bias=False)
        self.current=nn.Linear(64,64,bias=False)

    def forward(self,x,h):
        z,state=self.core(x,h)
        first=z.new_zeros(len(x),1,64) if h is None else h.transpose(0,1)
        prior=t.cat((first,z[:,:-1]),1)
        z=z+self.previous(prior)*self.current(z)
        for layer in (self.mix,self.again):
            u,v=layer(z).tanh().chunk(2,-1)
            z=u*(1+v)
        return self.read(z).reshape(*x.shape[:-1],2,2),state
