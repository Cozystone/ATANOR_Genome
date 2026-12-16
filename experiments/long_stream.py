"""Long, uneven, correlated exposure stress. No signal IDs leave the world."""
import torch as t
from .stream import world


def long_stream(seed,noise):
    g=t.Generator().manual_seed(seed+10000)
    test=t.Generator().manual_seed(seed+20000)
    x,y=world(seed,1,12,.8,128)
    x,y=x[0],y[0]*(.25+.75*t.rand(12,generator=g,dtype=t.double))
    for n in (4,8,12):
        for cycle in range(16):
            change=n-1
            if cycle==8:
                y[change].neg_()
            idx=t.randperm(n,generator=g)
            if cycle==8:
                idx=t.cat((t.tensor([change]),idx[idx!=change]))
            ids=t.cat((idx,t.zeros(3*n,dtype=t.long)))
            for j,i in enumerate(ids):
                e=t.randn(3,128,generator=g,dtype=t.double)
                pair=x[i]+noise*(e[:2]+e[2])/2**.5
                p=None
                if (cycle in (0,7,15) and j==len(ids)-1) or (cycle==8 and j==0):
                    q=x[:n,None]+noise*t.randn(n,256,128,generator=test,dtype=t.double)
                    p=(q,y[:n].clone(),x[:n],cycle)
                yield pair,y[i].clone(),p


if __name__=="__main__":
    import sys
    t.set_num_threads(1)
    start=int(sys.argv[1])
    for noise in (.01,.03):
        low=1
        for seed in range(start,start+6):
            for i,(_,_,p) in enumerate(long_stream(seed,noise)):
                if p:
                    q,y,x,_=p
                    low=min(low,float(((q@x.T).argmax(-1)==t.arange(len(y))[:,None]).double().mean(1).min()))
        print(noise,low,i+1)
