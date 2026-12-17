from .e13 import Trial,Contrast,t,sys,Path,json
from .cross13 import Crossed


def body(seed,net,opp,exchange):
    b=Trial(seed,net,opp)
    w=b.w
    w.__class__=Crossed
    w.g.manual_seed(seed+2100000+int(exchange))
    w.prepare(seed+2600000,opp)
    w.exchange=exchange
    if exchange:
        w.surface.manual_seed(seed+2700000)
    return b


@t.no_grad()
def test(seed):
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    pair=[body(seed,net,o,False) for o in (False,True)]
    out=[dict(growth=b.stream('new',True)) for b in pair]
    for i,r in enumerate(out):
        for name,state in [('kept',pair[i].state),('blank',net.blank()),('opposite',pair[1-i].state)]:
            x=body(seed,net,bool(i),True)
            x.state=state
            r[name]=x.stream('new')
        v=r['kept']
        r['transfer']=v['meal']>=.8 and v['hit']>=.8 and v['skip']<=.2 and v['whole']>=.79 and v['meal']>=.2+max(r[k]['meal'] for k in ('blank','opposite'))
    Path(f'runs/e13x_{seed}.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    test(int(sys.argv[1]))
