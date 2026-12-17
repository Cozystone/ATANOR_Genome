from .e12 import Trial,Path,json,t,sys
from .e12f import Contrast


@t.no_grad()
def run(seed):
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e12f_{seed}.pt',weights_only=True))
    rows=[]
    for opposite in (False,True):
        body=Trial(seed,net,opposite)
        body.stream('new',True)
        prior=body.state
        first=body.w.paint,body.w.laws
        body.w.sample(4,opposite)
        second=body.w.paint,body.w.laws
        growth=body.stream('new',True)
        r=dict(growth=growth)
        for index,(paint,laws) in enumerate((first,second)):
            for mode in ('blank','kept','prior'):
                fresh=Trial(seed,net,opposite)
                fresh.w.g.manual_seed(seed+1600000+index)
                fresh.w.x=t.randint(4,(1,),generator=fresh.w.g)
                fresh.w.paint,fresh.w.laws=paint,laws
                if mode=='kept':
                    fresh.state=body.state
                if mode=='prior':
                    fresh.state=prior
                r[mode+str(index)]=fresh.stream('new')
        r['passed']=all(r[key]['meal']>=.80 and r[key]['whole']>=.79
                        for key in ('kept0','kept1'))
        rows.append(r)
    path=Path(f'runs/e12stress_{seed}.json')
    if path.exists():
        for old,new in zip(json.loads(path.read_text()),json.loads(json.dumps(rows))):
            assert all(new[key]==value for key,value in old.items())
    path.write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    run(int(sys.argv[1]))
