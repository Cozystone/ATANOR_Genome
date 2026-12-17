from .e12d import Mixed,fit,run,sys
from torch import nn


class Product(nn.Module):
    def forward(self,z):
        u,v=z.chunk(2,-1)
        return u*(1+v)


class Interaction(Mixed):
    def __init__(self):
        super().__init__()
        self.mod=nn.Sequential(nn.Linear(34,128),Product(),nn.Linear(64,4))


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,Interaction,'e')
    run(seed,Interaction,'e')
