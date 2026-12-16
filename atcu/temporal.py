"""Calibrate common-mode noise from inter-event statistics."""
from statistics import NormalDist
from math import sqrt
from .dual import Dual


class Temporal(Dual):
    def __init__(self,rule,width):
        super().__init__(rule,width)
        self.last = None
        self.minimum = float("inf")

    def tensors(self):
        return super().tensors()+(self.last,self.last.new_tensor(self.minimum))

    def observe(self,pair,y):
        x = pair.mean(0)
        if self.last is not None:
            diff = x-self.last
            distance = float(diff@diff)
            if distance < x@x:
                self.minimum = min(self.minimum,distance/2)
        self.last = x
        super().observe(pair,y)

    def budget(self,delta):
        base = super().budget(delta)
        if self.minimum==float("inf") or self.energy==0:
            return base
        a = 2/(9*len(delta))
        z = NormalDist().inv_cdf(1/(self.count+1))
        estimate = self.minimum/(1-a+sqrt(a)*z)**3
        return base*max(1.,estimate*self.count/self.energy)
