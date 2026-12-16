"""Hold out a specific conjunction in all phases, including future phases."""
import torch as t
from .nested import Nested,nmse


class Conjunction(Nested):
    def latent(self,n,g,held):
        z=super().latent(n,g,held)
        z[:,self.n-1]=z[:,self.n-1].abs()*t.randn(n,generator=g).sign()
        if held:
            z[:,[0,3]]=z[:,[0,3]].abs()
        else:
            pattern=t.randint(3,(n,),generator=g)
            for i,j in enumerate((0,3)):
                z[:,j]=z[:,j].abs()*t.where(pattern==i,1,-1)
        return z


def preflight(start):
    t.set_num_threads(1)
    for n in (6,9,12):
        rows=[]
        for s in range(start,start+6):
            w=Conjunction(s)
            w.n=n
            x,y,_,z=w.test()
            a,b,_,u=w.test(False)
            assert (z[:,[0,3]]>0).all() and not (u[:,[0,3]]>0).all(1).any()
            rows.append([nmse(w.result(x@w.sensor[:12].T),y),nmse(x@t.linalg.lstsq(a,b).solution,y),
                         nmse(b[t.cdist(x,a).argmin(1)],y)])
        print(n,max(r[0] for r in rows),min(r[1] for r in rows),min(r[2] for r in rows))


if __name__=="__main__":
    import sys
    preflight(int(sys.argv[1]))
