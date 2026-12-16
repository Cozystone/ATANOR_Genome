"""Same appearance, opposite mechanics in paired universes."""
from .tide import Tide,t,whole


class Materials(Tide):
    def sample(self,count,opposite=False):
        self.paint=t.nn.functional.normalize(t.randn(self.n,count,12,generator=self.g),dim=-1)
        ranks=t.rand(self.n,count,generator=self.g).argsort(-1)
        self.laws=(ranks<count//2)^opposite

    def arrive(self):
        super().arrive()
        self.index=t.randint(self.paint.size(1),(self.n,),generator=self.g)
        row=t.arange(self.n)
        self.reverse=self.laws[row,self.index]
        self.texture=self.paint[row,self.index]

    def skin(self):
        return self.texture+.01*t.randn(self.n,12,generator=self.g)


if __name__=='__main__':
    t.set_num_threads(1)
    for rule in ('oracle','fixed','avoid'):
        w=Materials(12001,128,800000)
        w.sample(4)
        rows=[]
        for i in range(512):
            w.arrive()
            need=~w.visible&w.clear
            use=need&(rule!='avoid')
            w.act(0,w.bits())
            w.act(1,(((w.x+1)%4==w.block)==use).long())
            guess=((w.x+1)%4//2==w.hints[:,0]).long()
            w.act(2,t.where(use,w.image^(w.reverse.long()*(rule=='oracle')),guess))
            rows.append(t.stack((need,w.food==w.x,whole(w.store)),1))
        n,e,v=t.cat(rows).T
        print(rule,n.sum().item(),e[n==1].mean().item(),v.mean().item())
