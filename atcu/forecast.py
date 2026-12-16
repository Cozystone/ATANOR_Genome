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
