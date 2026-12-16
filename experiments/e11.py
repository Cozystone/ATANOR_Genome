from .learn11 import t,load,Correction,Conflict,plan,input_row,whole,Accumulate,Path,json
from .e09l import strict


def choose(s,c,x,h,k):
    p,h=s(x[:,None],h)
    q=p if c is None else c.predict(x[:,None],p,k.transpose(0,1))
    return (q[:,0,:,0]+.97*q[:,0,:,1]).argmax(1),h,p


def observe(c,x,p,a,y,k):
    if c is None:
        return k
    return c(x[:,None],p,a[:,None],y[:,None],k)[1]


@t.no_grad()
def old(s,c,seed,mode):
    w=Conflict(seed,128,800000)
    h=None
    k=t.zeros(1,w.n,32)
    a=t.zeros(w.n,dtype=t.long)
    rows=[]
    for _ in range(128):
        w.arrive()
        x=input_row(w.sense(0),a)
        alt=x.clone()
        alt[:,:12]-=2*(2*w.hints[:,0:1]-1)*w.mix[3]
        _,ha,pa=choose(s,c,alt,h,k)
        a,h,p=choose(s,c,x,h,k)
        y=w.act(0,a)
        ka=observe(c,alt,pa,a,y,k)
        k=observe(c,x,p,a,y,k)
        x=input_row(w.sense(1),a)
        other=choose(s,c,x,ha,ka)[0]
        a,h,p=choose(s,c,x,h,k)
        if mode=='snack':
            a=1-w.window
        hit=a==w.window
        pair=(hit==~w.visible)&(a!=other)
        k=observe(c,x,p,a,w.act(1,a),k)
        x=input_row(w.sense(2,mode=='swap'),a)
        a,h,p=choose(s,c,x,h,k)
        k=observe(c,x,p,a,w.act(2,a),k)
        rows.append(t.stack((w.visible,w.clear,hit,a==w.side,whole(w.store),pair),1))
    v,l,d,e,b,z=t.cat(rows).T
    r=dict(whole=b.mean().item(),paired=z[l==1].mean().item())
    for name,m in [('hidden',(v==0)&(l==1)),('known',(v==1)&(l==1)),('opaque',(v==0)&(l==0))]:
        r[name]=dict(view=d[m].mean().item(),meal=e[m].mean().item())
    return r


@t.no_grad()
def play(seed,c,mode,lengths=(83,157,107,113,139)):
    f,s,o,w,h,a=load(seed)
    u=Accumulate(f,s,o,h)
    u.step=4000
    k=t.zeros(1,1,32)
    rows=[]
    schedule=t.cat([t.full((length,1),bool(i%2)) for i,length in enumerate(lengths)])
    for i,rev in enumerate(schedule):
        w.arrive()
        w.reverse=rev if mode!='steady' else False
        if mode=='reset':
            k.zero_()
        for j in range(3):
            x=input_row(w.sense(j),a)
            a,h,p=choose(s,c,x,h,k)
            y=w.act(j,a)
            k=observe(c,x,p,a,y,k)
            if c is None and mode!='fixed':
                u(x,a,y)
        rows.append(t.stack((w.visible,w.clear,w.hit,w.food==w.x,whole(w.store)),1))
    v,l,d,e,b=t.cat(rows).T
    m=(v==0)&(l==1)
    rev=schedule.flatten()
    r=dict(whole=b.mean().item(),hit=d[m].mean().item(),need=e[m].mean().item(),
           skip=max(d[(v==1)&(l==1)].mean().item(),d[(v==0)&(l==0)].mean().item()),
           reverse=e[m&rev].mean().item(),returned=e[m&~rev&(t.arange(len(m))>=lengths[0])].mean().item())
    r['blocks']=[''.join(str(int(x)) for x in ev[mask]) for ev,mask in zip(e.split(lengths),m.split(lengths))]
    if mode=='live':
        check={q:old(s,c,seed,q) for q in ('normal','swap','snack')}
        check['floor']=.79
        r['old']=strict(check)
        r['old_read']=check
    return r


def run(seed,tag,cls=Correction):
    c=None
    if tag!='a':
        c=cls()
        c.load_state_dict(t.load(f'runs/e11{tag}_{seed}.pt',weights_only=True))
    r={mode:play(seed,c,mode) for mode in ('live','steady','reset' if c else 'fixed')}
    n=r['live']
    r['seed']=seed
    r['gates']=dict(meal=min(n['reverse'],n['returned'])>=.8,hit=n['hit']>=.8,
                    skip=n['skip']<=.2,whole=n['whole']>=.79,old=all(n['old'].values()),
                    steady=r['steady']['need']>=.85)
    if c:
        r['gates']['reset']=n['reverse']-r['reset']['reverse']>=.2
    print(seed,tag,r['gates'],n['blocks'],flush=True)
    Path(f'runs/e11{tag}_{seed}.json').write_text(json.dumps(r,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    for seed in sys.argv[1:]:
        for tag in ('a','b'):
            run(int(seed),tag)
