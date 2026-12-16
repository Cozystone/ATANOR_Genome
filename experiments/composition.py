"""Two consecutive synthetic observations. The learner gets x and then y only."""
import torch as t


class World:
    def __init__(self, seed):
        self.seed=seed
        self.gen=t.Generator().manual_seed(seed+100000)
        g=t.Generator().manual_seed(seed)
        self.sensor=t.linalg.qr(t.randn(128,128,generator=g)).Q
        self.effect=t.linalg.qr(t.randn(8,8,generator=g)).Q

    def latent(self,n,g,held):
        z=t.randn(n,128,generator=g)
        z[:,:8]=z[:,:8].sign()*(.5+t.rand(n,8,generator=g))
        z[:,7]=z[:,7].abs()*z[:,:7].sign().prod(1)*(-1 if held else 1)
        return z

    def render(self,z,g):
        x=z@self.sensor+.03*t.randn(z.shape,generator=g)
        return x,self.result(z[:,:8])

    def result(self,s):
        return (t.sin(s+s.roll(1,1))+t.tanh(s*s.roll(3,1)))@self.effect

    def batch(self,n=128):
        return self.render(self.latent(n,self.gen,False),self.gen)

    def test(self,held=True):
        g=t.Generator().manual_seed(self.seed+200000+int(held))
        z=self.latent(4096,g,held)
        x,y=self.render(z,g)
        changed=self.latent(len(x),g,held)
        changed[:,:8]=z[:,:8]
        alt,_=self.render(changed,g)
        return x,y,alt,z


def nmse(p,y):
    return float((p-y).square().sum()/y.square().sum())


def preflight(cls,start):
    t.set_num_threads(1)
    for seed in range(start,start+6):
        w=cls(seed)
        x,y,_,z=w.test()
        a,b,_,u=w.test(False)
        assert (z[:,:8].sign().prod(1)==-1).all() and (u[:,:8].sign().prod(1)==1).all()
        oracle=w.result(x@w.sensor[:8].T)
        linear=x@t.linalg.lstsq(a,b).solution
        print(seed,*(round(v,4) for v in [nmse(oracle,y),nmse(linear,y),
               nmse(b[t.cdist(x,a).argmin(1)],y)]))


if __name__=="__main__":
    import sys
    preflight(World,int(sys.argv[1]))
