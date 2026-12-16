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

class Separated(Temporal):
    def __init__(self,rule,width):
        super().__init__(rule,width)
        self.maximum = 0.

    def tensors(self):
        return super().tensors()+(self.last.new_tensor(self.maximum),)

    def observe(self,pair,y):
        if self.last is not None:
            diff = pair.mean(0)-self.last
            self.maximum = max(self.maximum,float(diff@diff)/2)
        super().observe(pair,y)

    def budget(self,delta):
        from math import log,exp
        d = len(delta)
        if self.maximum <= self.minimum*exp(2*sqrt(6*log(d)/d)):
            return Dual.budget(self,delta)
        return super().budget(delta)
