"""An exchangeable readout bank. Only training sees a future loss."""
import torch as t
from torch import nn


class Development(nn.Module):
    def __init__(self,width,seed):
        super().__init__()
        rng=t.Generator().manual_seed(seed+3200000)
        self.register_buffer('origin',t.linalg.qr(t.randn(width,width,generator=rng)).Q)
        self.turn=nn.Parameter(t.zeros(width,width))
        self.neuron=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1),nn.ReLU())

    def basis(self):
        a=self.turn-self.turn.T
        eye=t.eye(len(a),device=a.device,dtype=a.dtype)
        return self.origin@t.linalg.solve(eye+a,eye-a)

    def forward(self,w,information):
        def relative(x):
            return x/x.mean(-1,keepdim=True).clamp_min(t.finfo(x.dtype).eps)
        energy=w.squeeze(-1).square()
        features=t.stack((relative(energy),relative(information),
                          energy,information),-1)
        return self.neuron(features)
