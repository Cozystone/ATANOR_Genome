"""Local linear response learned from changes in the network's own outputs."""
import torch as t


def features(before, after):
    p,q,r = before
    u,v,s = after
    p,u,q,v = (x[...,0] for x in (p,u,q,v))
    def center(x):
        return x-x.mean(-1,keepdim=True)
    return t.stack((u-p,v-q,(s-r).expand_as(p),center(p)*(s-r),
                    center(u-p)*s),-1).double()


class Response:
    def __init__(self):
        self.inv = t.eye(5,dtype=t.double)
        self.w = t.zeros(5,dtype=t.double)

    def fit(self,x,y):
        # A shared law for all outputs. Normalize examples, not coordinates.
        for row,target in zip(x.reshape(-1,5),y.double().flatten(),strict=True):
            d = self.inv@row
            denom = row@row+row@d
            if denom>0:
                gain = d/denom
                self.inv -= t.outer(gain,d)
                self.w += gain*(target-row@self.w)

    def sensitivity(self,p):
        v = p[...,0].double()
        return self.w[2]+self.w[3]*(v-v.mean(-1,keepdim=True))
