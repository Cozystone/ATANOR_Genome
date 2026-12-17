from .continuous13 import Contrast,t,sys,run
from torch import nn


class Quadratic(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.linear=key
        n=key.out_features
        self.i,self.j=t.triu_indices(n,n)
        self.factor=t.where(self.i==self.j,1.,2.).sqrt()
        self.width=n+len(self.i)

    def forward(self,z):
        x=self.linear(z)
        return t.cat((x,x[...,self.i]*x[...,self.j]*self.factor),-1)


class Expanded(Contrast):
    def blank(self):
        n=self.key.width
        return t.eye(n,dtype=t.double),t.zeros(n,1,dtype=t.double)

    def evidence(self,z,p,a,y):
        err=y-p[...,0].gather(-1,a[...,None]).squeeze(-1)
        inp=t.cat((z,nn.functional.one_hot(a,2).float(),y[...,None],
                   err[...,None],err.square()[...,None]),-1)
        g=nn.functional.softplus(self.write(inp))
        sign=self.mod(z).chunk(2,-1)[0].gather(-1,a[...,None])
        return self.key(z)*sign*g,err[...,None]*g

    def change(self,state,z,p,a,y):
        inv,w=state
        key,value=self.evidence(z,p,a,y)
        key,value=key.double().flatten(),value.double().flatten()
        d=inv@key
        gain=d/(1+key@d)
        return inv-t.outer(gain,d),w+t.outer(gain,value-key@w)


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Expanded()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    net.key=Quadratic(net.key)
    run(seed,net,'v')
