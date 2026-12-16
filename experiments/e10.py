"""E10. No scorer branches enter the training stream."""
from .e09n import Update, average, train, Noisy, follow, strict, deepcopy, Path, json, t
from .e09l import decide, input_row, whole
from .track import Track
from .conflict import Conflict


def belt(net,seed):
    w=Conflict(seed,128,800000)
    r={m:follow(net,w,None,t.zeros(128,dtype=t.long),m)
       for m in ('normal','snack','swap')}
    r['floor']=.79
    r['gates']=strict(r)
    return r


@t.no_grad()
def test(net,w,h,last,mode,update,single=False):
    rows=[]
    pairs=[]
    for _ in range(512 if single else 128):
        w.arrive()
        if mode=='disconnect':
            w.drift=2*w.flash-1
        for j in range(3):
            x=input_row(w.sense(j,mode=='invert'),last)
            if single and mode in ('live','fixed'):
                if j==0:
                    alt=x.clone()
                    alt[:,:12]-=2*(2*w.hints[:,0:1]-1)*w.mix[3]
                    _,other=decide(net,alt,h)
                if j==1:
                    right=((w.x+1)%4==w.block).long()
                    alt=x.clone()
                    alt[:,:12]-=2*(2*right[:,None]-1)*w.mix[4]
                    reverse,_=decide(net,alt,h)
                    flip,_=decide(net,x,other)
            last,h=decide(net,x,h)
            if single and mode in ('live','fixed') and j==1:
                correct=(last==right)==(~w.visible)
                pairs.append(t.stack((w.clear,correct&(flip!=last),correct&(reverse!=last)),1))
            if j==1 and mode=='bypass':
                last=((w.x+1)%4==w.snack).long()
            if j==1 and mode=='disconnect':
                original=w.clear
                w.clear=t.zeros_like(original)
            y=w.act(j,last)
            if j==1 and mode=='disconnect':
                w.clear=original
            if update:
                update(x,last,y)
        rows.append(t.stack((w.visible,w.clear,w.hit,w.x==w.food,whole(w.store),w.from_x),1))
    v,c,hit,e,s,pos=t.cat(rows).T
    r=dict(whole=s.mean().item(),meal=e.mean().item())
    for key,mask in [('need',(v==0)&(c==1)),('known',(v==1)&(c==1)),('loose',(v==0)&(c==0))]:
        r[key]=dict(n=int(mask.sum()),hit=hit[mask].mean().item(),meal=e[mask].mean().item(),
                    positions=t.bincount(pos[mask].long(),minlength=4).tolist())
    if pairs:
        mask,flip,rev=t.cat(pairs).T
        r.update(hint=flip[mask].float().mean().item(),bearing=rev[mask].float().mean().item())
    return r


class Accumulate(Update):
    """Keep only the sum of gradients between recurrent chunks."""
    def __init__(self,*args):
        super().__init__(*args)
        self.count=0
        self.opt.zero_grad()

    @t.enable_grad()
    def __call__(self,x,a,y):
        self.chunk.append((x,a,y))
        if len(self.chunk)<9:
            return
        inputs,actions,target=[t.stack(v,1) for v in zip(*self.chunk)]
        self.chunk.clear()
        pred,self.h=self.fast(inputs,self.h)
        self.h=self.h.detach()
        near,far=pred.gather(2,actions[:,:,None,None].expand(-1,-1,1,2)).squeeze(2).unbind(-1)
        loss=(near-target).square().mean()
        loss=loss+(far[:,:-1]-pred.detach()[:,1:,:,0].amax(-1)).square().mean()
        loss.backward()
        self.count+=1
        if self.count*9>=128:
            for p in self.fast.parameters():
                p.grad.div_(self.count)
            self.opt.step()
            self.opt.zero_grad()
            self.step+=1
            average(self.slow,self.fast,self.step)
            self.count=0


def run(seed,single=False,accumulate=False,export=False):
    slow=None

    def track(net,step):
        nonlocal slow
        if slow is None:
            slow=deepcopy(net)
        else:
            average(slow,net,step)

    fast,b,h,a,opt=train(seed,Noisy,track,'optimizer')
    r=dict(seed=seed,before=belt(slow,seed))
    w=Track(seed,128,200000)
    states=[[b,h,a],[w,None,t.zeros_like(a)]]
    learner=Update(fast,slow,opt,h)
    for i in range(2000):
        state=states[i%2]
        env,learner.h,last=state
        for j in range(9):
            if j%3==0:
                env.arrive()
            x=input_row(env.sense(j%3),last)
            last=env.bits()
            learner(x,last,env.act(j%3,last))
        state[1:]=learner.h,last
    if single:
        w.n=1
        w.x,w.last,w.store=w.x[:1],w.last[:1],w.store[:1]
        learner.h=learner.h[:,:1].contiguous()
        last=last[:1]
    if export:
        return fast,slow,opt,w,learner.h,last
    for mode in ('live','fixed','bypass','invert','disconnect'):
        f,s,o=deepcopy((fast,slow,opt))
        u=(Accumulate if accumulate else Update)(f,s,o,learner.h)
        u.step=learner.step
        r[mode]=test(s,deepcopy(w),learner.h,last,mode,None if mode=='fixed' else u,single)
        if mode=='live':
            r['after']=belt(s,seed)
    n=r['live']
    old=r['after']['normal']['whole']
    r['gates']=dict(hit=n['need']['hit']>=.8,skip=max(n[k]['hit'] for k in ('known','loose'))<=.2,
                    meal=n['need']['meal']>=.85,benefit=all(n['need']['meal']-r[m]['need']['meal']>=.2
                    for m in ('bypass','invert')),whole=n['whole']>=.79 and n['whole']>r['bypass']['whole'],
                    old=old>=max(.79,r['before']['normal']['whole']-.02))
    tag='e10c' if accumulate else ('e10b' if single else 'e10')
    if single:
        r['gates'].update(pair=min(n['hint'],n['bearing'])>=.8,strict=all(r['after']['gates'].values()))
    Path('runs').mkdir(exist_ok=True)
    Path(f'runs/{tag}_{seed}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
    print(seed,r['gates'],n,flush=True)


if __name__=='__main__':
    import sys
    for seed in sys.argv[1:]:
        if seed=="--accumulate":
            continue
        run(int(seed),int(seed)>=10101,"--accumulate" in sys.argv)
