from copy import deepcopy
from pathlib import Path
import json
import torch as t
from atcu.plastic_move import PlasticMove
from atcu.agent import EventAgent
from .e04 import fast
from .e08 import train,evaluate,rollout
from .remap import remap,exposures


@t.no_grad()
def adapt(m,f,offset,shuffle=False):
    x,a,y=exposures(f,offset)
    if shuffle:
        y=y.roll(1,0)
    for before,u,after in zip(m.encode(x),a,m.encode(y)):
        m.move.observe(before,u,after)


def gates(r):
    dark=r["changed"]["dark"]["success"]
    return dict(**{k:all(r[k]["gates"].values()) for k in ("home","changed","back")},
                improvement=dark-max(r["stale"],r["shuffled"])>=.40)


def run(seed,tag="e08d",cls=PlasticMove):
    m,f=train(seed,EventAgent)
    m.requires_grad_(False)
    home=evaluate(m,f)
    g=t.Generator().manual_seed(seed+300000)
    burst=m.encode(f.sense(f.starts(False)[0].expand(128,2,2),g))
    m.move=cls(m.move,burst,fast(62101+(seed-80301)%3))
    original=f.moves.clone()
    remap(f)
    stale=rollout(m,f,True,True)["success"]
    other=deepcopy(m)
    adapt(other,f,0,True)
    shuffled=rollout(other,f,True,True)["success"]
    adapt(m,f,0)
    changed=evaluate(m,f)
    width=m.move.span.q.size(1)
    f.moves=original
    adapt(m,f,1)
    back=evaluate(m,f)
    r=dict(seed=seed,home=home,stale=stale,shuffled=shuffled,changed=changed,back=back,
           widths=[width,m.move.span.q.size(1)])
    r["gates"]=gates(r)
    print(seed,r["gates"],r["widths"],[round(v["dark"]["success"],3) for v in (home,changed,back)],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
