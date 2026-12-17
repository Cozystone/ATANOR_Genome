"""Two-step forecast. No world imports or evaluator state."""
import torch as t
from torch import nn
from .cell import transition


class Core(nn.Module):
    def __init__(self, direct=False, dense=False):
        super().__init__()
        self.direct=direct
        self.sense=nn.Sequential(nn.Linear(2,16),nn.Tanh())
        self.motor=nn.Linear(1,48)
        self.read=nn.Linear(16,2)
        self.body=nn.Linear(16,1)
        self.dense=nn.Linear(32,16) if dense else None
        self.opt=t.optim.Adam(self.parameters())

    def features(self,x,u):
        h=self.sense(x).unsqueeze(1).expand(-1,u.size(1),-1)
        a,b,c=self.motor(u.unsqueeze(-1)).chunk(3,-1)
        if self.dense is not None:
            return self.dense(t.cat([h,a],-1)).tanh()
        return transition(h,a,b,c)

    def logits(self,y):
        return self.body(self.sense(y)).squeeze(-1)

    @staticmethod
    def whole(logit):
        p=logit.sigmoid()
        return (1-p)*(1-(1-.2)**2)+p*(1-(1-.8)**2)

    def values(self,x,u):
        h=self.features(x,u)
        return self.whole(self.body(h).squeeze(-1) if self.direct else self.logits(self.read(h)))

    def observe(self,x,u,y,s):
        h=self.features(x,u)
        if self.direct:
            z=self.body(h).squeeze(-1)
            loss=0
        else:
            loss=(self.read(h)-y).square().mean()
            z=self.logits(y)
        loss=loss+nn.functional.binary_cross_entropy_with_logits(z,(s-.2)/.6)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
