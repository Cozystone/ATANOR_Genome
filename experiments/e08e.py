from .e08d import (Path,deepcopy,t,train,EventAgent,evaluate,rollout,remap,fast,
                   PlasticMove,gates,json)


@t.no_grad()
def act(m,f,offset,random,control=None,curve=None):
    g=t.Generator().manual_seed(f.seed+400000+offset)
    p=f.starts(False)
    p=p[~f.held(f.step(p[:,None],t.arange(4))).any(1)]
    p=p[t.randint(len(p),(128,),generator=g)]
    commands=t.randint(4,(128,),generator=g)
    before=m.encode(f.sense(p[:,None].expand(-1,2,-1),g))
    outcomes=[]
    for j,x in enumerate(before):
        if not random:
            commands[j]=m.choose(x[:1])[0]
        q=f.step(p[j],commands[j])
        y=m.encode(f.sense(q.expand(2,-1),g))
        m.move.observe(x,commands[j],y)
        outcomes.append(y)
        if curve is not None and j+1 in (4,16,32):
            curve[str(j+1)]=rollout(m,f,True,True)["success"]
    if control is not None:
        for x,a,y in zip(before,commands,t.stack(outcomes).roll(1,0)):
            control.move.observe(x,a,y)
    return commands.bincount(minlength=4).tolist()


def run(seed,cls=PlasticMove,tag="e08e",agent=EventAgent,warm=False,trace=False):
    m,f=train(seed,agent)
    m.requires_grad_(False)
    home=evaluate(m,f)
    g=t.Generator().manual_seed(seed+300000)
    burst=m.encode(f.sense(f.starts(False)[0].expand(128,2,2),g))
    m.move=cls(m.move,burst,fast(62101+(seed-80301)%3))
    cold=home
    original=f.moves.clone()
    data=[]
    for random in (False,True):
        model=deepcopy(m)
        if warm:
            warm_counts=act(model,f,2,random)
            home=evaluate(model,f)
        remap(f)
        stale=rollout(model,f,True,True)["success"]
        other=deepcopy(model)
        curve={} if trace else None
        counts=act(model,f,0,random,other,curve)
        shuffled=rollout(other,f,True,True)["success"]
        changed=evaluate(model,f)
        width=model.move.span.q.size(1)
        f.moves=original
        returned=act(model,f,1,random)
        back=evaluate(model,f)
        r=dict(seed=seed,random=random,home=home,stale=stale,shuffled=shuffled,
               changed=changed,back=back,counts=[counts,returned],
               widths=[width,model.move.span.q.size(1)])
        if warm:
            r.update(cold=cold,warm_counts=warm_counts)
        if trace:
            r["curve"]=curve
        r["gates"]=gates(r)
        data.append(r)
    print(seed,[(all(r["gates"].values()),round(r["changed"]["dark"]["success"],2),
                 round(r["back"]["dark"]["success"],2)) for r in data])
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
