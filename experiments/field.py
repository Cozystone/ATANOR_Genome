"""Sensor-only toroidal foraging. Latent positions live in the world and scorer."""
import torch as t


class Field:
    def __init__(self,seed):
        self.seed=seed
        g=t.Generator().manual_seed(seed+80000)
        self.mix=t.linalg.qr(t.randn(128,128,generator=g)).Q
        self.moves=t.tensor([[1,0],[-1,0],[0,1],[0,-1]])[t.randperm(4,generator=g)]
        self.cells=t.cartesian_prod(t.arange(-2,3),t.arange(-2,3))
        self.rng=t.Generator().manual_seed(seed+90000)

    @staticmethod
    def held(p):
        return (p.abs()==2).all(-1)

    @staticmethod
    def hit(p):
        return (p==0).all(-1)

    def step(self,p,a):
        return (p+self.moves[a]+2)%5-2

    def sense(self,p,g):
        angle=(p.float()+.25*(t.rand(p.shape,generator=g)-.5))*(2*t.pi/5)
        v=t.cat((angle.sin(),angle.cos()),-1)
        noise=t.randn(*p.shape[:-1],124,generator=g)
        return t.cat((v,.1*noise),-1)@self.mix

    def starts(self,kind):
        valid=~self.hit(self.cells)
        return self.cells[valid & (self.held(self.cells)==kind)]

    def sample(self,n=128):
        # Spontaneous uniform motor commands. Exclude trajectories touching
        # any withheld cell before termination, never resample just a command.
        g=self.rng
        cells=self.starts(False)
        p=cells[t.randint(len(cells),(n*4,),generator=g)]
        first=p
        actions=t.randint(4,(8,len(p)),generator=g)
        live=t.ones(len(p),dtype=t.bool)
        keep=live.clone()
        ys=[]
        for j,a in enumerate(actions):
            p=t.where(live[:,None],self.step(p,a),p)
            keep &= ~self.held(p)
            if j==0:
                end=p
            hit=self.hit(p)&live
            # store .25 -> .75 on ingestion, otherwise unchanged
            ys.append(hit.float()*((1-.25**2)-(1-.75**2)))
            live &= ~hit
        ids=keep.nonzero().flatten()[:n]
        assert len(ids)==n
        near=ys[0][ids]
        far=sum(.97**j*y[ids] for j,y in enumerate(ys[1:],1))
        return self.sense(first[ids],g),actions[0,ids],self.sense(end[ids],g),near,far


def preflight(start):
    t.set_num_threads(1)
    for seed in range(start,start+6):
        f=Field(seed)
        g=t.Generator().manual_seed(seed+100000)
        p=f.starts(True).repeat(2048,1)
        assert (p.abs().sum(1)==4).all()
        random=p.clone()
        counts=[]
        for j in range(8):
            a=f.step(p[:,None],t.arange(4)).abs().sum(-1).argmin(1)
            p=t.where(f.hit(p)[:,None],p,f.step(p,a))
            random=t.where(f.hit(random)[:,None],random,f.step(random,t.randint(4,(len(p),),generator=g)))
            if j in (3,7):
                counts.append(float(f.hit(random).float().mean()))
        assert f.hit(p).all()
        # One fixed command repeated cannot reach food from a corner.
        x,a,z,y,v=f.sample()
        print(seed,counts,a.bincount().tolist(),int((y+v>0).sum()))


if __name__=="__main__":
    import sys
    preflight(int(sys.argv[1]))
