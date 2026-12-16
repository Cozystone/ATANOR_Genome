from .e08e import t,train,EventAgent,fast,act,rollout,evaluate,json,Path
from .changes import orders
from .e08 import effect
from atcu.motor_basis import MotorBasis


@t.no_grad()
def opposite(m,f):
    g=t.Generator().manual_seed(f.seed+110001)
    p=f.starts(True).repeat_interleave(512,0)
    h=m.encode(f.sense(-p,g))
    for _ in range(8):
        a=m.choose(h)
        p=t.where(f.hit(p)[:,None],p,f.step(p,a))
        h=m.move(h,a)
    return float(f.hit(p).float().mean())


def passed(b):
    return (min(b["dark"]["success"],b["old"])>=.80 and min(b["dark"]["by"])>=.60
            and b["effect"]>=.90 and b["dark"]["success"]-b["opposite"]>=.40)


def gates_i(r):
    blocks=r["blocks"]
    return (all(r["home"]["gates"].values()) and all(passed(b) for b in blocks)
            and sum(b["dark"]["success"]-b["stale"] for b in blocks)>=.40*len(blocks))


def run(seed):
    m,f=train(seed,EventAgent)
    m.requires_grad_(False)
    g=t.Generator().manual_seed(seed+300000)
    burst=m.encode(f.sense(f.starts(False)[0].expand(128,2,2),g))
    m.move=MotorBasis(m.move,burst,fast(62101+(seed-80301)%3))
    act(m,f,2,False)
    r=dict(seed=seed,home=evaluate(m,f),blocks=[])
    for j,order in enumerate(orders(seed)):
        f.moves=f.moves[order]
        stale=rollout(m,f,True,True)["success"]
        counts=act(m,f,j+3,False)
        r["blocks"].append(dict(order=order.tolist(),counts=counts,stale=stale,
            dark=rollout(m,f,True,True),old=rollout(m,f,False,True)["success"],
            effect=effect(m,f),opposite=opposite(m,f),width=m.move.span.q.size(1)))
    r["passed"]=gates_i(r)
    print(seed,r["passed"],sum(passed(b) for b in r["blocks"]),
          [round(b["dark"]["success"],2) for b in r["blocks"]],flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e08i_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
