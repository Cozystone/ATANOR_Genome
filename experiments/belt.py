"""Continuous two-lane stream. Three frames per arriving pair of trays."""
import torch as t


def whole(s):
    return 1-(1-s).square()


class Belt:
    def __init__(self,seed,n,key):
        self.n=n
        self.g=t.Generator().manual_seed(seed+key)
        self.mix=t.linalg.qr(t.randn(12,12,generator=t.Generator().manual_seed(seed))).Q
        self.store=t.full((n,),.5)
        self.last=t.zeros(n)

    def bits(self):
        return t.randint(2,(self.n,),generator=self.g)

    def arrive(self):
        self.side=self.bits()
        self.window=self.bits()
        self.visible=self.bits().bool()
        self.clear=self.bits().bool()
        self.flash=self.bits()
        self.image=self.bits()

    def sense(self,j,swap=False):
        z=t.randn(self.n,12,generator=self.g)
        z[:,:8]=0
        z[:,j]=1
        if j==0:
            z[:,3]=(2*self.side-1)*self.visible
        if j==1:
            z[:,4]=2*self.window-1
            z[:,5]=2*self.clear.float()-1
        if j==2:
            z[:,3]=(2*self.image-1)*(-1 if swap else 1)
        z[:,6]=self.store
        z[:,7]=self.last
        z[:,8:]*=.1
        return z@self.mix

    def act(self,j,a):
        gain=0.
        if j==1:
            glance=a==self.window
            self.image=t.where(glance&self.clear,self.side,self.flash)
            gain=.1*(~glance).float()
        if j==2:
            gain=.5*(a==self.side).float()
        s=self.store*.5+gain
        self.last=whole(s)-whole(self.store)
        self.store=s
        return self.last


def preflight(seed):
    for policy in ("oracle","snack","random"):
        w=Belt(seed,128,800000)
        scores=[]
        meals=[]
        for _ in range(128):
            w.arrive()
            w.act(0,w.bits())
            use=~w.visible&w.clear
            a=t.where(use,w.window,1-w.window) if policy=="oracle" else 1-w.window
            w.act(1,w.bits() if policy=="random" else a)
            b=t.where(w.visible,w.side,w.image) if policy!="random" else w.bits()
            w.act(2,b)
            scores.append(whole(w.store))
            meals.append((b==w.side).float())
        print(seed,policy,round(float(t.stack(scores).mean()),4),round(float(t.stack(meals).mean()),4))


if __name__=="__main__":
    import sys
    t.set_num_threads(1)
    for s in range(int(sys.argv[1]),int(sys.argv[1])+6):
        preflight(s)
