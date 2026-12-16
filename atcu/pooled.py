from math import log, sqrt
from .track import Track


class Pooled(Track):
    def __init__(self,rule,width):
        super().__init__(rule,width)
        self.count = 0
        self.energy = 0.

    def budget(self,delta):
        self.count += 1
        self.energy += float(delta@delta)
        d = len(delta)
        a = log(self.count+1)
        return 2*self.energy/self.count*(1+2*sqrt(a/d)+2*a/d)
