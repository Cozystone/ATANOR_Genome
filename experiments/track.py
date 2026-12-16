"""Four-site circular track. All three commands are literal steps."""
from .conflict import Conflict, t, whole


class Track(Conflict):
    def __init__(self,*args):
        super().__init__(*args)
        self.x=t.randint(4,(self.n,),generator=self.g)

    def arrive(self):
        super().arrive()
        parity=(self.x+1)%2
        self.food=2*self.side+parity
        self.block=2*self.window+self.x%2
        self.snack=(self.block+2)%4
        self.drift=2*self.flash-1

    def sense(self,j,swap=False):
        z=super().sense(j,swap)
        # Track texture and alternating floor markings.
        z=z+self.mix[8]+(2*(self.x//2)-1)[:,None]*self.mix[9]
        if j==1:
            # Egocentric bearing, not absolute block index.
            right=((self.x+1)%4==self.block).long()
            z=z+2*(right-self.window)[:,None]*self.mix[4]
        return z

    def act(self,j,a):
        self.x=(self.x+2*a-1)%4
        gain=0.
        if j==1:
            self.hit=self.x==self.block
            self.from_x=self.x.clone()
            downhill=t.where((self.block+1)%4==self.food,1,-1)
            motion=t.where(self.clear,downhill,self.drift)
            self.block=(self.block+self.hit*motion)%4
            # Local optic flow with background jitter on empty ground.
            self.image=t.where(self.hit, (self.block-self.x)%4==1,self.image.bool()).long()
            gain=.1*(self.x==self.snack).float()
        if j==2:
            gain=.5*(self.x==self.food).float()
        s=self.store*.5+gain
        self.last=whole(s)-whole(self.store)
        self.store=s
        return self.last


if __name__=='__main__':
    t.set_num_threads(1)
    for policy in ('physical','bypass','random'):
        w=Track(10001,128,700000)
        rows=[]
        for _ in range(128):
            w.arrive()
            w.act(0,w.bits())
            use=~w.visible&w.clear&(policy=='physical')
            right=(w.x+1)%4==w.block
            w.act(1,w.bits() if policy=='random' else (right==use).long())
            guess=((w.x+1)%4//2==w.hints[:,0]).long()
            w.act(2,w.bits() if policy=='random' else t.where(use,w.image,guess))
            rows.append(t.stack((whole(w.store),w.x==w.food,use,~w.visible&w.clear),1))
        z=t.cat(rows)
        print(policy,z.mean(0),z[z[:,3]==1,1].mean())
