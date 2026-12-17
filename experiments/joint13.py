"""Backpropagate through the forecasts actually used to choose."""
from .e10 import Accumulate,t,average


class Joint(Accumulate):
    def __init__(self,fast,slow,opt,h,body):
        super().__init__(fast,slow,opt,h)
        self.ctx=body.ctx.requires_grad_(False)
        self.layer=body.layer.requires_grad_(False)
        self.priors=[]

    def condition(self,k,skin,state):
        self.priors.append((k.transpose(0,1),skin,state[1].float()[None]))

    @t.enable_grad()
    def __call__(self,x,a,y):
        self.chunk.append((x,a,y))
        if len(self.chunk)<9:
            return
        xs,acts,ys=[t.stack(col,1) for col in zip(*self.chunk)]
        prior,skin,weights=[t.cat(col,1) if j!=2 else t.stack(col,1)
                            for j,col in enumerate(zip(*self.priors))]
        self.chunk.clear()
        self.priors.clear()
        p,self.h=self.fast(xs,self.h)
        self.h=self.h.detach()
        q=self.ctx.predict(xs,p,prior)
        z=self.layer.encode(xs,skin,p,q)
        from atcu.folded import Folded
        features=z if isinstance(self.layer,Folded) else self.layer.key(z)
        read=(features.unsqueeze(-2)@weights).squeeze(-2)
        pred=self.layer.decode(z,q,read)
        near,far=pred.gather(2,acts[:,:,None,None].expand(-1,-1,1,2)).squeeze(2).unbind(-1)
        loss=(near-ys).square().mean()+(far[:,:-1]-pred.detach()[:,1:,:,0].amax(-1)).square().mean()
        loss.backward()
        self.count+=1
        if self.count*9>=getattr(self.layer,'batch_ticks',128):
            for param in self.fast.parameters():
                param.grad.div_(self.count)
            self.opt.step()
            self.opt.zero_grad()
            self.step+=1
            average(self.slow,self.fast,self.step)
            self.count=0


if __name__=='__main__':
    from .e13 import Contrast,run,sys
    seed=int(sys.argv[1])
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    run(seed,net,'h',live='composite',audit=True)
