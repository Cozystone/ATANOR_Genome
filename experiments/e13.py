from .e12 import Trial,Path,json,t,sys
from .e12f import Contrast
from .field13 import Field


class Local(Contrast):
    def blank(self):
        return None,t.zeros(16,1,dtype=t.double)

    def change(self,state,z,p,a,y):
        _,w=state
        k,v=self.evidence(z,p,a,y)
        k=k.double().flatten()
        return None,w+t.outer(k,(v.double().flatten()-k@w)/(1+k@k))


def field(seed,net,opp,read=False):
    b=Trial(seed,net,opp)
    w=b.w
    w.__class__=Field
    w.g.manual_seed(seed+2100000+int(read))
    w.prepare(seed+2200000,opp)
    if read:
        w.surface.manual_seed(seed+2300000)
    return b


def updater(seed,b,mode=True):
    from .e10 import Accumulate
    from .learn11 import load
    fast,_,opt,*_=load(seed)
    if mode=='composite':
        from .joint13 import Joint
        u=Joint(fast,b.base,opt,None,b)
    else:
        u=Accumulate(fast,b.base,opt,None)
    u.step=4000
    return u


def stress(seed,net,opp,live=False,audit=False):
    b=Trial(seed,net,opp)
    r={}
    u=updater(seed,b,live) if live else None
    sets=[]
    for j in range(2):
        if j:
            b.w.sample(4,opp)
        sets.append((b.w.paint,b.w.laws))
        r['growth'+str(j)]=b.stream('new',True,u)
    for j,(paint,laws) in enumerate(sets):
        x=Trial(seed,net,opp)
        x.w.g.manual_seed(seed+1600000+j)
        x.w.x=t.randint(4,(1,),generator=x.w.g)
        x.w.paint,x.w.laws=paint,laws
        x.base=b.base
        x.state=b.state
        r['kept'+str(j)]=x.stream('new')
    r['passed']=all(r[k]['meal']>=.80 and r[k]['whole']>=.79 for k in ('kept0','kept1'))
    if live:
        r['updates']=u.step-4000
    if audit:
        r['old']=b.old_read(seed)
        for name in ('steady','switch'):
            x=Trial(seed,net,opp)
            x.base,x.state=b.base,b.state
            r[name]=x.stream(name)
        r['preserved']=all(r['old'].values()) and r['steady']['meal']>=.85 and r['switch']['meal']>=.8
    return r


@t.no_grad()
def run(seed,net,tag,live=False,audit=False):
    bodies=[field(seed,net,o) for o in (False,True)]
    rows=[dict(growth=b.stream('new',True,updater(seed,b,live) if live else None)) for b in bodies]
    for i,r in enumerate(rows):
        for name,state in [('kept',bodies[i].state),('blank',net.blank()),('opposite',bodies[1-i].state)]:
            test=field(seed,net,bool(i),True)
            test.base=bodies[i].base
            test.state=state
            r[name]=test.stream('new')
        v=r['kept']
        r['transfer']=v['meal']>=.8 and v['hit']>=.8 and v['skip']<=.2 and v['whole']>=.79 and v['meal']>=.2+max(r[k]['meal'] for k in ('blank','opposite'))
        if tag=='a':
            r['stress']=json.loads(Path(f'results/e12/e12stress_{seed}.json').read_text())[i]
        else:
            r['stress']=stress(seed,net,bool(i),live,audit)
        print(tag,seed,i,v['meal'],r['transfer'],r['stress']['passed'],flush=True)
    Path(f'runs/e13{tag}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    seed=int(sys.argv[1])
    for tag,cls in [('a',Contrast),('b',Local)]:
        net=cls()
        net.load_state_dict(t.load(f'runs/e12f_{seed}.pt',weights_only=True))
        run(seed,net,tag)
