"""Prequential signed change in body prediction error."""
import torch as t


class Impact:
    def __init__(self):
        self.w = t.zeros(9,dtype=t.double)
        self.inv = t.eye(9,dtype=t.double)
        self.stats = t.zeros(3,3,dtype=t.double)

    def forecast(self, errors, ids):
        e = errors.double()
        delta = e[1:] - e[0]
        cross = 2*(e[0]*delta).mean(1)
        power = delta.square().mean(1)
        features = t.stack((cross, power, cross+power),1)
        # RMS-normalize each proposal, retaining amplitude separately.
        scale = features.norm(dim=1,keepdim=True).clamp_min(1e-15)
        x = (t.eye(3,dtype=t.double)[ids-1,:,None]*(features/scale)[:,None,:]).flatten(1)
        return x, x@self.w

    def observe(self, pending, errors):
        ids,x,pred = pending
        loss = errors.double().square().mean(1)
        target = loss[1:]-loss[0]
        self.stats[ids-1] += t.stack((t.ones_like(pred),target.square(),(pred-target).square()),1)
        for row,y in zip(x,target):
            d = self.inv@row
            gain = d/(1+row@d)
            self.inv -= t.outer(gain,d)
            self.w += gain*(y-row@self.w)
