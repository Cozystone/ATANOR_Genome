"""Exogenous reversal of coupled motion only. No new sensor."""
from .track import Track,t,whole


class Tide(Track):
    reverse=False

    def act(self,j,a):
        y=super().act(j,a)
        if j==1:
            flip=self.hit & self.clear & self.reverse
            self.block=(self.block+2*flip)%4
            self.image=self.image ^ flip.long()
        return y


def plan(n):
    return t.cat([t.full((k,n),bool(i%2)) for i,k in enumerate((83,157,107,113,139))])


if __name__=='__main__':
    t.set_num_threads(1)
    for rule in ('oracle','old','bypass'):
        w=Tide(11001,128,300000)
        points=[]
        for rev in plan(w.n):
            w.arrive()
            w.reverse=rev
            w.act(0,w.bits())
            need=~w.visible&w.clear
            use=need&(rule!='bypass')
            w.act(1,(((w.x+1)%4==w.block)==use).long())
            guess=((w.x+1)%4//2==w.hints[:,0]).long()
            w.act(2,t.where(use,w.image^(rev.long()*(rule=='oracle')),guess))
            points.append(t.stack((need,rev,w.x==w.food,whole(w.store)),1))
        n,r,e,s=t.cat(points).T
        print(rule,s.mean().item(),[e[(n==1)&(r==v)].mean().item() for v in (0,1)])
