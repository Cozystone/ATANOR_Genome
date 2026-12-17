from atcu.synapse import Synapse,nn,t
from .grow12 import fit,sys
from .e12 import run


class Nonlinear(Synapse):
    def __init__(self):
        super().__init__()
        self.read=nn.Linear(34,64)
        self.mod=nn.Linear(4,64)
        self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,4))

    def decode(self,z,q,r):
        return q+self.out(self.read(z)*(1+self.mod(r))).reshape_as(q)


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,Nonlinear,'b')
    run(seed,Nonlinear,'b')
