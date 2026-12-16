from .e09m import Noisy,train,deepcopy,t,follow,strict,json,Path


class Update:
    def __init__(self,fast,slow,opt,h):
        self.fast,self.slow,self.opt,self.h=fast,slow,opt,h
        self.chunk=[]
        self.step=2000

    @t.enable_grad()
    def __call__(self,x,a,y):
        self.chunk.append((x,a,y))
        if len(self.chunk)<9:
            return
        inputs,actions,target=[t.stack(v,1) for v in zip(*self.chunk)]
        self.chunk.clear()
        pred,self.h=self.fast(inputs,self.h)
        self.h=self.h.detach()
        sel=pred.gather(2,actions[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        near,far=sel.unbind(-1)
        loss=(near-target).square().mean()
        loss=loss+(far[:,:-1]-pred.detach()[:,1:,:,0].amax(-1)).square().mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.step+=1
        average(self.slow,self.fast,self.step)


@t.no_grad()
def average(slow,net,step):
    t._foreach_lerp_(list(slow.parameters()),list(net.parameters()),step**-.5)


def run(seed):
    slow=None
    def track(net,step):
        nonlocal slow
        if slow is None:
            slow=deepcopy(net)
        else:
            average(slow,net,step)
    fast,w,h,last,opt=train(seed,Noisy,track,"optimizer")
    for live in (True,False):
        r=dict(seed=seed,floor=.79,live=live)
        for mode in ("normal","swap","snack"):
            f,s,o=deepcopy((fast,slow,opt))
            update=Update(f,s,o,h) if live else None
            r[mode]=follow(s,w,h,last,mode,update)
            if live:
                assert update.step==2042
        r["gates"]=strict(r)
        print(seed,live,all(r["gates"].values()),r["normal"]["paired"],flush=True)
        tag="e09n" if live else "e09n_fixed"
        Path("runs").mkdir(exist_ok=True)
        Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
