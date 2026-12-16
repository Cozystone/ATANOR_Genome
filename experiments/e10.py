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
def test(net,w,h,last,mode,update):
    rows=[]
    for _ in range(128):
        w.arrive()
        if mode=='disconnect':
            w.drift=2*w.flash-1
        for j in range(3):
            x=input_row(w.sense(j,mode=='invert'),last)
            last,h=decide(net,x,h)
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
    return r


def run(seed):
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
    for mode in ('live','fixed','bypass','invert','disconnect'):
        f,s,o=deepcopy((fast,slow,opt))
        u=Update(f,s,o,learner.h)
        u.step=learner.step
        r[mode]=test(s,deepcopy(w),learner.h,last,mode,None if mode=='fixed' else u)
        if mode=='live':
            r['after']=belt(s,seed)
    n=r['live']
    old=r['after']['normal']['whole']
    r['gates']=dict(hit=n['need']['hit']>=.8,skip=max(n[k]['hit'] for k in ('known','loose'))<=.2,
                    meal=n['need']['meal']>=.85,benefit=all(n['need']['meal']-r[m]['need']['meal']>=.2
                    for m in ('bypass','invert')),whole=n['whole']>=.79 and n['whole']>r['bypass']['whole'],
                    old=old>=max(.79,r['before']['normal']['whole']-.02))
    Path('runs').mkdir(exist_ok=True)
    Path(f'runs/e10_{seed}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
    print(seed,r['gates'],n,flush=True)


if __name__=='__main__':
    import sys
    for seed in sys.argv[1:]:
        run(int(seed))
