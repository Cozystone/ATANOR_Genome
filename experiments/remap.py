"""Actuator interventions. No motor identities or labels go to the agent."""
import torch as t
from .field import Field


def remap(f):
    f.moves=f.moves.roll(1,0)


def exposures(f,offset):
    g=t.Generator().manual_seed(f.seed+200000+offset)
    cells=f.starts(False)
    p=cells[t.randint(len(cells),(512,),generator=g)]
    a=t.randint(4,(len(p),),generator=g)
    q=f.step(p,a)
    ids=(~f.held(q)).nonzero().flatten()[:128]
    assert len(ids)==128
    def pair(v):
        return t.stack([f.sense(v,g),f.sense(v,g)],1)
    return pair(p[ids]),a[ids],pair(q[ids])


def preflight(start):
    t.set_num_threads(1)
    for seed in range(start,start+6):
        f=Field(seed)
        old=f.moves.clone()
        remap(f)
        assert not (f.moves==old).all(1).any()
        sizes=[]
        for offset in (0,1):
            x,a,y=exposures(f,offset)
            sizes.append(a.bincount(minlength=4).tolist())
            f.moves=old
        print(seed,sizes)


if __name__=="__main__":
    import sys
    preflight(int(sys.argv[1]))
