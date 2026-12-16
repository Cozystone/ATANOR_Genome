"""Learn outcomes and sensory transitions from executed commands."""
import torch as t
from torch import nn
from .cell import ATCU


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Linear(128,16,bias=False)
        self.move=ATCU(4,16)
        self.decode=nn.Linear(16,128,bias=False)
        self.mix=nn.Linear(16,128)
        self.out=nn.Linear(64,2)

    def features(self,h):
        u,v=self.mix(h).tanh().chunk(2,-1)
        return u*(1+v)

    def body(self,h):
        return self.out(self.features(h))

    def forward(self,x,a):
        h=self.move(self.encode(x),a)
        return self.decode(h),self.body(h)

    def candidates(self,h):
        a=t.arange(4).expand(len(h),4)
        return self.move(h[:,None].expand(-1,4,-1),a)

    def choose(self,h):
        return self.body(self.candidates(h)).sum(-1).argmax(-1)


class EventAgent(Agent):
    def __init__(self):
        super().__init__()
        self.event=nn.Linear(64,1)

    def body(self,h):
        z=self.features(h)
        near,far=self.out(z).unbind(-1)
        return t.stack((near*self.event(z).squeeze(-1).sigmoid(),far),-1)

    def objective(self,x,a,z,y,v):
        h=self.move(self.encode(x),a)
        u=self.features(h)
        signed,far=self.out(u).unbind(-1)
        changed=(y!=0).float()
        likelihood=nn.functional.binary_cross_entropy_with_logits(self.event(u).flatten(),changed)
        magnitude=((signed-y).square()*changed).mean()
        return (likelihood+magnitude+(far-v).square().mean()+
                (self.decode(h)-z).square().mean()+(h-self.encode(z).detach()).square().mean())
