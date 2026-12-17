"""Learn an activity feeding plastic synapses from future prediction errors."""
import torch as t
from torch import nn


class Trajectory(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.key=nn.Linear(base.read.in_features,1)
        self.log_noise=nn.Parameter(t.zeros(()))
        self.register_buffer("fast",t.zeros(1,1,base.read.out_features))
        self.direct=False

    @property
    def core(self):
        return self

    def features(self,x,u):
        return self.base.features(x,u)

    def read(self,h):
        return self.base.read(h)+self.key(h)*self.fast

    def score(self,z):
        return self.base.whole(self.base.logits(z))

    def values(self,x,u):
        return self.score(self.read(self.features(x,u)))

    def correction(self,k,residual):
        return k*residual/(k.square()+self.log_noise.exp())

    def change(self,x,u,y,s,fixed=False):
        h=self.features(x,u)
        residual=y-self.read(h)
        if fixed:
            return (h.transpose(1,2)@residual)/h.square().sum(-1,keepdim=True).clamp_min(t.finfo(h.dtype).eps)
        return self.correction(self.key(h),residual)

    def forecast(self,x,u,delta):
        h=self.features(x,u)
        return self.read(h)+(h@delta if delta.size(1)>1 else self.key(h)*delta)

    def sequence(self,x,u,y,initial,long):
        # Each lane is a distinct world. Only temporal derivatives differ.
        h=self.features(x.reshape(-1,2),u.reshape(-1,1)).reshape(*u.shape,-1)
        slow=self.base.read(h)
        keys=self.key(h)
        f=initial
        predictions=[]
        for k,z,target in zip(keys.split(1,1),slow.split(1,1),y.split(1,1)):
            predictions.append(z+k*f)
            previous=f if long else f.detach()
            f=previous+self.correction(k,target-z-k*previous)
        return t.cat(predictions,1),f.detach()
