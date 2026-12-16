"""One physical position, a sequence of consumable targets, hidden motor changes."""
import torch as t
from .field import Field
from .changes import orders


class Walk:
    def __init__(self,seed):
        self.f=Field(seed)
        g=t.Generator().manual_seed(seed+700000)
        self.targets=self.f.cells[t.randint(25,(2048,),generator=g)]
        self.p=t.zeros(2,dtype=t.long)
        self.index=-1
        self.advance()
        self.changes=orders(seed)

    def advance(self):
        self.index+=1
        while (self.p==self.targets[self.index]).all():
            self.index+=1

    def relative(self):
        return (self.p-self.targets[self.index]+2)%5-2

    def switch(self,b):
        if b:
            self.f.moves=self.f.moves[self.changes[b-1]]

    def execute(self,a):
        self.p=self.f.step(self.p,a)
        return self.relative()


def ceiling(seed,oracle):
    w=Walk(seed)
    g=t.Generator().manual_seed(seed+710000)
    counts=[]
    for b in range(10):
        w.switch(b)
        hits=0
        for _ in range(128):
            a=w.f.step(w.relative(),t.arange(4)).abs().sum(1).argmin() if oracle else t.randint(4,(),generator=g)
            if w.f.hit(w.execute(a)):
                hits+=1
                w.advance()
        counts.append(hits)
    return counts


if __name__=="__main__":
    import sys
    start=int(sys.argv[1])
    for s in range(start,start+6):
        print(s,sum(ceiling(s,True)),sum(ceiling(s,False)))
