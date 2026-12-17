"""WEAVE fast synapses on learned activity. Only parameter statistics persist."""
import torch as t
from .temporal import TemporalWeave


class Plastic(TemporalWeave):
    def __init__(self,motors,mode):
        super().__init__(motors,'signed')
        self.mode = mode
        self.register_buffer('gram',t.eye(32,dtype=t.double))
        self.register_buffer('fast',t.zeros(32,dtype=t.double))

    def response(self,x,u,prior,wipe=False):
        image,activity,_ = self.field(x,u,prior)
        keys = activity.permute(0,2,3,1,4)
        if self.mode=='plain' or wipe:
            return image,keys
        return image+keys@self.fast.float(),keys

    @t.no_grad()
    def adapt(self,keys,residual):
        if self.mode=='plain':
            return
        k = keys.detach().reshape(-1, self.fast.numel()).double()
        self.gram.addmm_(k.T,k)
        err = k.T@residual.detach().double().flatten()
        if self.mode=='diagonal':
            change = err/self.gram.diagonal()
        elif self.mode=='scalar':
            change = err/(1+self.gram.trace()-len(self.gram))
        else:
            change = t.linalg.solve(self.gram,err)
        self.fast.add_(change)
