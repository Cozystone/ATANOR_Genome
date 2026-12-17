"""Parallel local synapses. A motor stimulus modulates competition among edges."""
import torch as t
from torch import nn


def command_path(motors):
    return nn.Sequential(nn.Linear(motors,32),nn.SiLU(),nn.Linear(32,32))


class Weave(nn.Module):
    def __init__(self,motors):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(25,32),nn.SiLU(),nn.Linear(32,32))
        self.command = command_path(motors)
        self.edges = nn.Linear(32,25,bias=False)

    def forward(self,image,command):
        n,h,w,c = image.shape
        planes = image.permute(0,3,1,2).reshape(n*c,1,h,w)
        neighbors = t.nn.functional.unfold(t.nn.functional.pad(
            planes,(2,2,2,2),mode='replicate'),5).transpose(1,2)
        x = neighbors.reshape(n,c,h,w,25)
        delta = x-planes.reshape(n,c,h,w,1)
        channels = self.local(delta)
        stimulus = self.command(command)[:,None,None,None,:]
        competition = (channels+stimulus+channels*stimulus).tanh()
        weights = self.edges(competition).softmax(-1)
        return image+(weights*delta).sum(-1).permute(0,2,3,1)
