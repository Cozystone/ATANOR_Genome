from .e11e import Mixed,sys,fit,load,run
from torch import nn


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.mod=nn.Linear(23,46)
        self.gru=nn.GRU(23,32,batch_first=True)

    def forward(self,z,h):
        u,v=self.mod(z).chunk(2,-1)
        return self.gru(z+u*v,h)


class Context(Mixed):
    def __init__(self):
        super().__init__()
        self.core=Interaction()


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,load(seed)[1],Context,'f')
    run(seed,'f',Context)
