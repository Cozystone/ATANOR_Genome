"""Fast falsification only. Requires local weights from core_compare prepare."""
from time import perf_counter
start=perf_counter()
import json
import torch as t
from .core_compare import model
from .core_gate import stream,rate
from .core_life import world
from .core_world import draw,finish
from .core_update import evaluate,trial
from atcu.core_v1 import OutputPlastic


@t.no_grad()
def probe(kind,seed,bank):
    m=OutputPlastic(model(kind))
    m.load_state_dict(t.load(f'runs/output_{kind}_{seed}.pt',weights_only=True))
    import copy
    bank[kind,seed]=copy.deepcopy(m)
    c=m.core
    g=stream(90000+seed)
    q,v=draw(g,128,True)
    y=world(q,v,'A')
    truth=finish(y,v)
    z=m.signal(q,v)[1]
    read=lambda:rate(c.values(q,v),truth)
    one=dict(normal=read(),exchange=rate(m.score(z.roll(128,0)),truth),
             block=rate(m.score(z*0),truth),actual=rate(m.score(y),truth))
    two=evaluate(m,trial(g,256))
    # Uninterrupted writes, no slow Adam. Never use the probe targets for updates.
    x,u=draw(g,24)
    store=[]
    for j,k in enumerate('ABABABAB'+'R'*8+'A'*8):
        a,b=x[j:j+1],u[j:j+1,:1]
        r=world(a,b,k)
        d=m.change(a,b,r,finish(r,b))[0].T
        c.read.weight.add_(d[:,:-1])
        c.read.bias.add_(d[:,-1])
        store.append(read())
    ok1=(one['normal']>=.8 and one['normal']-max(one['exchange'],one['block'])>=.1
         and one['actual']>=one['normal']-.02)
    ok2=(two['flip']['normal']>=max(.8,two['flip']['frozen']+.1)
         and two['same']['normal']>=two['same']['frozen']-.02)
    ok3=(min(store[:8]+store[16:])>=one['normal']-.05 and max(store[8:16])<=.05)
    return dict(one=one,two=two,accuracy_on_A=store,checks=[ok1,ok2,ok3])


def main():
    t.set_num_threads(1)
    bank={}
    for kind in ('atcu','gru','mlp'):
        rows=[probe(kind,i,bank) for i in range(1,7)]
        print(kind,[sum(vals) for vals in zip(*(r['checks'] for r in rows))],
              'joint',sum(all(r['checks']) for r in rows))
        with open(f'runs/micro_{kind}.json','w') as f:
            json.dump(rows,f,indent=2)
    from .core_scan import scan
    out=scan(bank)
    with open('runs/micro_long.json','w') as f:
        json.dump(out,f,indent=2)
    for k in ('atcu','gru','mlp'):
        print(k,'long >=.95',sum(min(r.values())>=.95 for key,r in out.items() if k in key))
    print('seconds inside python',round(perf_counter()-start,3))


if __name__=='__main__':
    main()
