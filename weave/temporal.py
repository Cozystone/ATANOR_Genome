"""WEAVE with parallel temporal edges. No state passed between calls."""
from .neural import Weave
import torch as t
from torch import nn


class TemporalWeave(Weave):
    def __init__(self,motors,variant):
        super().__init__(motors)
        if variant not in ('time','signed','static'):
            raise ValueError(variant)
        self.variant = variant
        self.motion = nn.Linear(25,32,bias=False)
        if variant!='time':
            self.edges = nn.Linear(32,26,bias=False)
            nn.init.zeros_(self.edges.weight)

    def field(self,image,command,previous=None):
        if previous is None or self.variant=='static':
            previous = image
        n,h,w,c = image.shape
        changes = image-previous
        planes = t.stack((image,changes)).permute(0,1,4,2,3).reshape(-1,1,h,w)
        patches = t.nn.functional.unfold(t.nn.functional.pad(
            planes,(2,2,2,2),mode='replicate'),5).transpose(1,2)
        local,motion = patches.reshape(2,n,c,h,w,25).unbind()
        delta = local-image.permute(0,3,1,2)[...,None]
        channels = self.local(delta)+self.motion(motion)
        stimulus = self.command(command)[:,None,None,None,:]
        activity = (channels+stimulus+channels*stimulus).tanh()
        weights = self.edges(activity)
        if self.variant=='time':
            weights = weights.softmax(-1)
        else:
            delta = t.cat((delta,changes.permute(0,3,1,2)[...,None]),-1)
        return image+(weights*delta).sum(-1).permute(0,2,3,1),activity,delta

    def forward(self,image,command,previous=None):
        return self.field(image,command,previous)[0]
