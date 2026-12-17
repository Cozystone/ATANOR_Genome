from .e12d import Mixed,fit,run,sys
from torch import nn
import torch as t


class Spread(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain=nn.Sequential(nn.Linear(68,64),nn.SiLU(),nn.Linear(64,2))

    def forward(self,z):
        p=z[...,-8:-4:2]
        scale,mix=self.gain(t.cat((z,z.square()),-1)).chunk(2,-1)
        sign=(p-p.mean(-1,keepdim=True))*(1+scale)
        return t.cat((sign,mix.expand_as(p)),-1)


class Contrast(Mixed):
    def __init__(self):
        super().__init__()
        self.mod=Spread()


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,Contrast,'f')
    run(seed,Contrast,'f')
