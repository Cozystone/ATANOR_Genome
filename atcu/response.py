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

    design = staticmethod(features)

    def sensitivity(self,p,q,r):
        v = p[...,0].double()
        return self.w[2]+self.w[3]*(v-v.mean(-1,keepdim=True))


class General:
    """Learn both output responses independently. No centering or output signs."""
    def __init__(self):
        self.i,self.j = t.triu_indices(9,9)
        self.w = t.zeros(54,2,dtype=t.double)
        self.inv = t.eye(54,dtype=t.double)

    def lift(self,p,q,r):
        v = t.cat((p.flatten(-2),q.flatten(-2),r),-1).double()
        return t.cat((v,v[...,self.i]*v[...,self.j]),-1)

    def design(self,a,b):
        return self.lift(*b)-self.lift(*a)

    def fit(self,x,y):
        for row,target in zip(x.reshape(-1,54),y.double().reshape(-1,2),strict=True):
            d = self.inv@row
            denom = row@row+row@d
            if denom>0:
                gain = d/denom
                self.inv -= t.outer(gain,d)
                self.w += t.outer(gain,target-row@self.w)

    def sensitivity(self,p,q,r):
        v = t.cat((p.flatten(-2),q.flatten(-2),2*r),-1).double()
        return self.w[8]+v@self.w[9:][self.j==8]

    def surrogate(self,p,q,r,actual):
        estimate = (self.lift(p,q,r)@self.w).to(actual.dtype)
        near = actual[...,0].detach()+(estimate-estimate.detach())
        return t.stack((near,actual[...,1]),-1)
