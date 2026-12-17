from .e13w import Matched,t,sys,run
from torch import nn


class Sphere(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.linear=key
        n=key.out_features+1
        self.i,self.j=t.triu_indices(n,n)
        self.factor=t.where(self.i==self.j,1.,2.).sqrt()
        self.width=len(self.i)

    def forward(self,z):
        x=self.linear(z)
        x=nn.functional.normalize(t.cat((t.ones_like(x[...,:1]),x),-1),dim=-1)
        return x[...,self.i]*x[...,self.j]*self.factor


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Matched()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    net.key=Sphere(net.key)
    run(seed,net,'z')
