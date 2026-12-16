"""Optional static sensor calibration. The reference image is unknown."""
from math import log,sqrt
from .dual import Dual


class Calibrated(Dual):
    def calibrate(self,burst):
        self.energy=float(burst.mean(1).var(0).sum())

    def budget(self,delta):
        self.count+=1
        a=log(self.count+1)/len(delta)
        return 2*self.energy*(1+2*sqrt(a)+2*a)
