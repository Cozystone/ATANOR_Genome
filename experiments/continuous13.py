"""Three consecutive regimes, no resets until the final read-only tests."""
from .e13 import t,sys,Trial,field,Field,updater,Path,json,Contrast


def old_sets(seed,b,sets):
    rows={}
    for j,(paint,laws) in enumerate(sets):
        x=Trial(seed,b.layer,False)
        x.w.g.manual_seed(seed+1600000+j)
        x.w.x=t.randint(4,(1,),generator=x.w.g)
        x.w.paint,x.w.laws=paint,laws
        x.base,x.state=b.base,b.state
        rows['kept'+str(j)]=x.stream('new')
    rows['passed']=all(r['meal']>=.80 and r['whole']>=.79 for r in rows.values())
    return rows


@t.no_grad()
def run(seed,net,tag='u',observer=None,make_update=updater):
    bodies=[]
    rows=[]
    for opp in (False,True):
        b=Trial(seed,net,opp)
        u=make_update(seed,b,'composite')
        sets=[]
        for i in range(2):
            if i:
                b.w.sample(4,opp)
            sets.append((b.w.paint,b.w.laws))
            b.stream('new',True,u)
        prior=old_sets(seed,b,sets)
        b.w.__class__=Field
        b.w.prepare(seed+2200000,opp)
        growth=b.stream('new',True,u)
        post=old_sets(seed,b,sets)
        post['old']=b.old_read(seed)
        for name in ('steady','switch'):
            x=Trial(seed,net,opp)
            x.base,x.state=b.base,b.state
            post[name]=x.stream(name)
        post['preserved']=all(post['old'].values()) and post['steady']['meal']>=.85 and post['switch']['meal']>=.80
        rows.append(dict(prior=prior,stress=post,growth=growth,updates=u.step-4000))
        if observer is not None:
            observer(b,sets,opp)
        bodies.append(b)
    for i,r in enumerate(rows):
        for name,state in [('kept',bodies[i].state),('blank',net.blank()),('opposite',bodies[1-i].state)]:
            x=field(seed,net,bool(i),True)
            x.base,x.state=bodies[i].base,state
            r[name]=x.stream('new')
        v=r['kept']
        r['transfer']=v['meal']>=.8 and v['hit']>=.8 and v['skip']<=.2 and v['whole']>=.79 and v['meal']>=.2+max(r[k]['meal'] for k in ('blank','opposite'))
    if tag is None:
        return rows
    Path(f'runs/e13{tag}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    run(seed,net)
