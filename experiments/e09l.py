from copy import deepcopy
from .e09e import train,input_row,whole,gates,t,json,Path
from .e09k import Noisy


def decide(net,x,h):
    pred,state=net(x[:,None],h)
    return (pred[:,0,:,0]+.97*pred[:,0,:,1]).argmax(1),state


@t.no_grad()
def follow(net,world,h,last,mode,update=None):
    w=deepcopy(world)
    rows=[]
    for _ in range(128):
        w.arrive()
        x=w.sense(0)
        # Flip just the preview component in simulator coordinates.
        alt=x-2*(2*w.hints[:,0:1]-1)*w.mix[3]
        _,alternate=decide(net,input_row(alt,last),h)
        start=input_row(x,last)
        last,h=decide(net,start,h)
        delta=w.act(0,last)
        if update:
            update(start,last,delta)
        current=input_row(w.sense(1),last)
        hypothetical,_=decide(net,current,alternate)
        last,h=decide(net,current,h)
        if mode=="snack":
            last=1-w.window
        view=last==w.window
        paired=t.where(w.visible,~view&(hypothetical==w.window),view&(hypothetical!=w.window))
        delta=w.act(1,last)
        if update:
            update(current,last,delta)
        final=input_row(w.sense(2,mode=="swap"),last)
        last,h=decide(net,final,h)
        delta=w.act(2,last)
        if update:
            update(final,last,delta)
        rows.append(t.stack((w.visible,w.clear,view,last==w.side,whole(w.store),paired),1))
    visible,clear,c,d,e,pair=t.cat(rows).T
    out=dict(whole=float(e.mean()),meal=float(d.mean()),paired=float(pair[clear==1].mean()))
    for name,v,k in (("hidden",0,1),("known",1,1),("opaque",0,0),("both",1,0)):
        mask=(visible==v)&(clear==k)
        out[name]=dict(n=int(mask.sum()),view=float(c[mask].mean()),meal=float(d[mask].mean()))
    return out


def strict(r):
    a,b=r["normal"],r["snack"]
    return dict(**gates(r),memory=a["paired"]>=.8,
                benefit=a["hidden"]["meal"]-b["hidden"]["meal"]>=.10 and a["whole"]>b["whole"])


def run(seed):
    net,w,h,last=train(seed,Noisy,continuation=True)
    r={k:follow(net,w,h,last,k) for k in ("normal","swap","snack")}
    r.update(seed=seed,floor=.79)
    r["gates"]=strict(r)
    print(seed,all(r["gates"].values()),r["normal"]["paired"],r["normal"]["whole"],r["snack"]["whole"])
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e09l_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
