"""One stationary nonlinear law, changing support, no phase identifier."""
import torch as t
from .composition import World,nmse


class Nested(World):
    def __init__(self,seed):
        super().__init__(seed)
        g=t.Generator().manual_seed(seed+300000)
        self.effects=t.linalg.qr(t.randn(4,8,3,generator=g)).Q.mT
        self.n=6

    def result(self,s):
        b=s.reshape(len(s),4,3)
        z=t.sin(b+b.roll(1,2))+t.tanh(b*b.roll(1,2))
        return (z.permute(1,0,2)@self.effects).sum(0)

    def render(self,z,g):
        v=z@self.sensor+.03*t.randn(z.shape,generator=g)
        return v,self.result(z[:,:12])

    def latent(self,n,g,held):
        z=t.randn(n,128,generator=g)
        z[:,:12]=z[:,:12].sign()*(.5+t.rand(n,12,generator=g))
        z[:,self.n:12]=0
        z[:,self.n-1]=z[:,self.n-1].abs()*z[:,:self.n-1].sign().prod(1)*(-1 if held else 1)
        return z

    def test(self,held=True):
        g=t.Generator().manual_seed(self.seed+500000+10*self.n+int(held))
        z=self.latent(4096,g,held)
        x,y=self.render(z,g)
        changed=self.latent(len(x),g,held)
        changed[:,:12]=z[:,:12]
        alt,_=self.render(changed,g)
        return x,y,alt,z


def preflight(start,cls=Nested):
    t.set_num_threads(1)
    for n in (6,9,12):
        rows=[]
        for s in range(start,start+6):
            w=cls(s)
            w.n=n
            x,y,_,z=w.test()
            a,b,_,u=w.test(False)
            assert (z[:,:n].sign().prod(1)==-1).all() and (u[:,:n].sign().prod(1)==1).all()
            rows.append([nmse(w.result(x@w.sensor[:12].T),y),nmse(x@t.linalg.lstsq(a,b).solution,y),
                         nmse(b[t.cdist(x,a).argmin(1)],y)])
        print(n,max(r[0] for r in rows),min(r[1] for r in rows),min(r[2] for r in rows))


if __name__=="__main__":
    import sys
    preflight(int(sys.argv[1]))
