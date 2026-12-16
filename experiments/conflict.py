"""Two always-present noisy views. No visibility channel, no certainty label."""
from .belt import Belt,t,whole


class Conflict(Belt):
    def arrive(self):
        super().arrive()
        self.hints=(self.side[:,None]+(t.rand(self.n,2,generator=self.g)<.125).long())%2
        self.visible=self.hints[:,0]==self.hints[:,1]

    def sense(self,j,swap=False):
        z=t.randn(self.n,12,generator=self.g)
        z[:,:8]=0
        z[:,j]=1
        if j==0:
            z[:,3]=2*self.hints[:,0]-1
        if j==1:
            z[:,3]=2*self.hints[:,1]-1
            z[:,4]=2*self.window-1
            z[:,5]=2*self.clear.float()-1
        if j==2:
            z[:,3]=(2*self.image-1)*(-1 if swap else 1)
        z[:,6]=self.store
        z[:,7]=self.last
        z[:,8:]*=.1
        return z@self.mix


def preflight(seed):
    w=Conflict(seed,128,810000)
    totals=[]
    for _ in range(128):
        w.arrive()
        w.act(0,w.bits())
        use=~w.visible&w.clear
        w.act(1,t.where(use,w.window,1-w.window))
        w.act(2,t.where(use,w.image,w.hints[:,0]))
        totals.append(t.stack((whole(w.store),use.float(),(w.hints[:,0]==w.side).float()),1))
    print(seed,t.cat(totals).mean(0).tolist())


if __name__=="__main__":
    import sys
    t.set_num_threads(1)
    for seed in range(int(sys.argv[1]),int(sys.argv[1])+6):
        preflight(seed)
