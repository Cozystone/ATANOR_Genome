"""Continuous random materials. No surface is presented twice."""
from .materials import Materials,t,whole


class Field(Materials):
    def prepare(self,seed,opposite):
        self.surface=t.Generator().manual_seed(seed)
        self.axis=t.nn.functional.normalize(t.randn(self.n,12,generator=self.surface),dim=-1)
        self.opposite=opposite

    def arrive(self):
        super().arrive()
        z=t.randn(self.n,12,generator=self.surface)
        perpendicular=z-(z*self.axis).sum(-1,keepdim=True)*self.axis
        noise=t.nn.functional.normalize(perpendicular,dim=-1)
        sign=t.randint(2,(self.n,),generator=self.surface)
        self.texture=(noise+(2*sign[:,None]-1)*self.axis)/(2**.5)
        self.reverse=sign.bool()^self.opposite


if __name__=='__main__':
    t.set_num_threads(1)
    for oracle in (False,True):
        w=Field(11101,128,2100000)
        w.sample(4)
        w.prepare(2200000,False)
        rows=[]
        for _ in range(512):
            w.arrive()
            use=~w.visible&w.clear
            w.act(0,w.bits())
            w.act(1,(((w.x+1)%4==w.block)==use).long())
            guess=((w.x+1)%4//2==w.hints[:,0]).long()
            infer=(w.skin()*w.axis).sum(-1)>0
            w.act(2,t.where(use,w.image^(infer.long()*oracle),guess))
            rows.append(t.stack((use,w.x==w.food,whole(w.store)),1))
        m,e,v=t.cat(rows).T
        print(oracle,m.sum().item(),e[m==1].mean().item(),v.mean().item())
