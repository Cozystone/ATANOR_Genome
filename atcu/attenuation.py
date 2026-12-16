"""ATCU with a learned loss of magnitude, initialized at the identity."""
import torch as t
from torch import nn
from torch.nn.functional import normalize, embedding
from .cell import ATCU, dot


class Attenuated(ATCU):
    def __init__(self, actions, width):
        super().__init__(actions, width)
        self.amount = nn.Parameter(t.zeros(actions))

    def strength(self):
        return self.amount.clamp(0, 1)

    def forward(self,h,action):
        u,v,w=(embedding(action,bank) for bank in (self.u,self.v,self.w))
        def skew(x):
            return dot(x,u)*v-dot(x,v)*u
        k=skew(h)
        area=(dot(u,u)*dot(v,v)-dot(u,v).square()).clamp_min(0)
        z=h+2*(k+skew(k))/(1+area)
        direction=normalize(w,dim=-1)
        return z-self.strength()[action][...,None]*dot(z,direction)*direction


class Folded(Attenuated):
    def strength(self):
        a = self.amount
        return t.where(a >= 0, a, -a).clamp_max(1)
