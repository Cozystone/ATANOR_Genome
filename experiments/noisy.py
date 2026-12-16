"""E06. Independent repeated exposures of a latent sensory event."""
import torch as t
from .stream import world


def stream(seed, noise, width=128, continuous=False):
    x,y = world(seed,1,12,.8,width)
    x,y = x[0],y[0]
    if continuous:
        y = y*(.25+.75*t.rand(12,generator=t.Generator().manual_seed(seed+30000),dtype=x.dtype))
    rng = t.Generator().manual_seed(seed+10000)
    test = t.Generator().manual_seed(seed+20000)
    for n in (4,8,12):
        for cycle in range(16):
            active = 0 if n==4 else n-4
            if cycle==8:
                y[active].neg_()
            ids = t.randperm(n,generator=rng) if cycle!=8 else t.cat(
                (t.tensor([active]),t.arange(n)[t.arange(n)!=active]))
            for j,i in enumerate(ids):
                pair = x[i]+noise*t.randn(2,width,generator=rng,dtype=x.dtype)
                probe = None
                if (cycle in (0,7,15) and j==n-1) or (cycle==8 and j==0):
                    query = x[:n,None]+noise*t.randn(n,256,width,generator=test,dtype=x.dtype)
                    probe = (query,y[:n].clone(),x[:n],cycle)
                yield pair,y[i].clone(),probe


def varied(seed,noise):
    yield from stream(seed,noise,continuous=True)


if __name__=="__main__":
    t.set_num_threads(1)
    for noise in (.01,.03):
        worst,lowest=0,1
        for s in range(66001,66007):
            samples=[]
            for pair,_,p in stream(s,noise):
                samples.append(pair.mean(0))
                if p:
                    q,y,x,_=p
                    pred=q@(t.linalg.pinv(x)@y)
                    worst=max(worst,float((pred-y[:,None]).square().mean(1).max()))
                    lowest=min(lowest,float((pred*y[:,None]>0).double().mean(1).min()))
            assert t.linalg.matrix_rank(t.stack(samples))==128
        print(noise,worst,lowest,len(samples))
