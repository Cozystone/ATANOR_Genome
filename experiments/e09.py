from .walk import Walk,ceiling,t
from .e08 import train
from atcu.agent import EventAgent
from .e04 import fast
from atcu.motor_basis import MotorBasis
from pathlib import Path
import json
from copy import deepcopy


@t.no_grad()
def walk(m,seed,learn,cls=MotorBasis):
    w=Walk(seed)
    g=t.Generator().manual_seed(seed+770000)
    def sense(rel):
        return m.encode(w.f.sense(rel.expand(2,2),g))
    burst=m.encode(w.f.sense(w.relative().expand(128,2,2),g))
    m.move=cls(m.move,burst,fast(62101+(seed-90001)%3))
    rows=[]
    for b in range(10):
        w.switch(b)
        errors=[]
        actions=[]
        contacts=[]
        for i in range(128):
            x=sense(w.relative())
            a=m.choose(x[:1])[0]
            actions.append(int(a))
            pred=m.move(x.mean(0),a)
            rel=w.execute(a)
            y=sense(rel)
            errors.append(float((pred-y.mean(0)).square().mean()))
            if learn:
                m.move.observe(x,a,y)
            if w.f.hit(rel):
                contacts.append(i)
                w.advance()
        rows.append(dict(actions=actions,contacts=contacts,errors=errors,width=m.move.span.q.size(1)))
    return rows


def metrics(r):
    ref=sum(r["oracle"][1:])
    ratio=lambda arm: sum(len(b["contacts"]) for b in r[arm][1:])/ref
    e=t.tensor([v["errors"] for v in r["online"][1:]])
    return ratio("online"),ratio("frozen"),float(e[:,:16].mean()),float(e[:,-16:].mean())


def passed(r):
    a,b,c,d=metrics(r)
    return a>=.75 and a-b>=.30 and d<c


if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    m,_=train(seed,EventAgent)
    r=dict(seed=seed,oracle=ceiling(seed,True),random=ceiling(seed,False),
           online=walk(deepcopy(m),seed,True),frozen=walk(m,seed,False))
    print(seed,passed(r),metrics(r))
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e09_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")
