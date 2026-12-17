"""Challenge nearest-example transfer: rotate the larger distraction."""
from .field13 import Field,Materials,t


class Crossed(Field):
    def prepare(self,seed,opposite):
        super().prepare(seed,opposite)
        basis=t.randn(self.n,12,3,generator=self.surface)
        self.basis=t.linalg.qr(basis).Q.transpose(1,2)
        self.exchange=False

    def arrive(self):
        Materials.arrive(self)
        group=t.randint(2,(self.n,),generator=self.surface)
        sign=2*t.randint(2,(self.n,1),generator=self.surface)-1
        nuisance=self.basis[t.arange(self.n),1+(group^int(self.exchange))]
        target=(2*group[:,None]-1)*self.basis[:,0]
        self.texture=(target+2*sign*nuisance)/(5**.5)
        self.reverse=group.bool()^self.opposite


if __name__=='__main__':
    t.set_num_threads(1)
    w=Crossed(11101,1,2100000)
    w.sample(4)
    w.prepare(2600000,False)
    samples=[]
    for shift in (False,True):
        w.exchange=shift
        pairs=[]
        for _ in range(512):
            w.arrive()
            pairs.append((w.skin(),w.reverse.clone()))
        samples.append([t.cat(col) for col in zip(*pairs)])
    (x,a),(y,b)=samples
    print('nearest',float((a[(y@x.T).argmax(1)]==b).float().mean()))
    print('linear',float(((y@t.linalg.lstsq(x,2*a.float()-1).solution>0)==b).float().mean()))
