"""Signed online dual regression with learned read, write and precision."""
import torch as t
from torch import nn


class Synapse(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(34,16,bias=False)
        self.write=nn.Sequential(nn.Linear(39,64),nn.SiLU(),nn.Linear(64,5))
        self.read=nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,16))

    def encode(self,x,skin,p,q):
        return t.cat((x,skin,p.flatten(-2),q.flatten(-2)),-1)

    def evidence(self,z,p,a,y):
        err=y-p[...,0].gather(-1,a[...,None]).squeeze(-1)
        inp=t.cat((z,nn.functional.one_hot(a,2).float(),y[...,None],
                   err[...,None],err.square()[...,None]),-1)
        field=self.write(inp)
        g=nn.functional.softplus(field[...,4:])
        return self.key(z)*g,field[...,:4]*g

    def decode(self,z,q,r):
        return q+(self.read(z).unflatten(-1,(4,4))@r[...,None]).reshape_as(q)

    def forward(self,z,p,q,a,y):
        # Gram factor of the causal sequence, used only during meta-training.
        k,v=self.evidence(z,p,a,y)
        l=t.linalg.cholesky(k@k.mT+t.eye(k.size(1),device=z.device,dtype=z.dtype))
        cross=t.linalg.solve_triangular(l,k@self.key(z).mT,upper=False).mT
        innovation=t.linalg.solve_triangular(l,v,upper=False)
        return self.decode(z,q,cross.tril(-1)@innovation)

    def blank(self):
        return t.eye(16,dtype=t.double),t.zeros(16,4,dtype=t.double)

    def predict(self,state,z,q):
        return self.decode(z,q,self.key(z)@state[1].to(z.dtype))

    def change(self,state,z,p,a,y):
        inv,w=state
        key,value=self.evidence(z,p,a,y)
        key,value=key.double().reshape(16),value.double().reshape(4)
        d=inv@key
        gain=d/(1+key@d)
        return inv-t.outer(gain,d),w+t.outer(gain,value-key@w)
