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


class Slope(Impact):
    def __init__(self):
        super().__init__()
        self.energy = t.zeros(3,dtype=t.double)
        self.peak = self.energy.clone()
        self.product = self.energy.clone()

    def forecast(self, errors, ids):
        loss = errors.double().square().mean(1)
        x = loss[1:]-loss[0]
        slope = self.product/(self.energy+self.peak).clamp_min(t.finfo(t.double).tiny)
        return x, x*slope[ids-1]

    def observe(self, pending, errors):
        ids,x,pred = pending
        loss = errors.double().square().mean(1)
        y = loss[1:]-loss[0]
        i = ids-1
        self.stats[i] += t.stack((t.ones_like(pred),y.square(),(pred-y).square()),1)
        self.energy[i] += x.square()
        self.peak[i] = t.maximum(self.peak[i],x.square())
        self.product[i] += x*y
