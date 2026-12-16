"""E04-F independent seeds. Compare a common sensory frame to weight transport."""
import json
from pathlib import Path
import torch as t
from .shared import Shared
from .e04 import features, fast, score, motion, step
from .e04b import Tied, evaluate
from .check_e04 import check


class Reverse(Shared):
    def batch(self,key,group,steps,n=128):
        return super().batch(key,1-group,steps,n)

    def cues(self,key,n=512):
        return tuple(t.roll(v,2,dims=1) for v in super().cues(key,n))


@t.no_grad()
def common(h, y, rule, state):
    old = score(state,h,y)[:2]
    for i in (2,3):
        state = rule.observe(state,h[:,i],y[:,i])
    new = score(state,h,y)
    changed = y.clone()
    changed[:,0].neg_()
    state = rule.observe(state,h[:,0],changed[:,0])
    return [old,new,score(state,h,changed)]


def replication(seed, reverse, variant="base", offset=0, mixed=False, probe=None, continuation=None):
    t.set_num_threads(1)
    t.manual_seed(seed)
    env = (Reverse if reverse else Shared)(seed)
    if mixed:
        from .mixed import Mixed, MixedReverse
        env = (MixedReverse if reverse else Mixed)(seed)
    net = Tied()
    if variant in ("learned","folded"):
        from atcu.attenuation import Attenuated, Folded
        cell = (Folded if variant=="folded" else Attenuated)(4,8).double()
        cell.load_state_dict(net.cell.state_dict(),strict=False)
        net.cell=cell
    if variant == "isometry":
        net.cell.w.requires_grad_(False).zero_()
    opt = t.optim.Adam(net.parameters())
    rule = fast(62101+(seed-64701)%3)
    cues = env.cues(seed+1000+offset)
    tests = [env.batch(seed+2000+offset+i,i,5,2048) for i in (0,1)]
    def train(j,group):
        batch = env.batch(seed*10000+j,group,j%5+1)
        assert batch[1].unique().numel()==4
        step(net,opt,batch)
    for j in range(1000):
        train(j,0)
    h0 = features(net,cues)
    basis = net.basis().detach()
    y = cues[2]
    state = rule.blank(h0[:,0])
    sense = rule.blank(h0[:,0])
    for i in (0,1):
        state = rule.observe(state,h0[:,i],y[:,i])
        sense = rule.observe(sense,h0[:,i]@basis.T,y[:,i])
    row = dict(seed=seed,reverse=reverse,initial=score(state,h0,y)[:2],
               before=[motion(net,d) for d in tests],during=[])
    if probe is not None:
        probe(net, env, rule, row)
    for j in range(1000,2000):
        train(j,1)
        if (j+1)%250 == 0:
            e = evaluate(net,cues,rule,state,h0,basis)
            h = features(net,cues)@net.basis().detach().T
            e["common"] = common(h,y,rule,sense)
            e["gap"] = max(abs(x-z) for l,r in zip(e["carry"],e["common"])
                           for a,b in zip(l,r) for x,z in zip(a,b))
            row["during"].append(e)
            if probe is not None:
                probe(net, env, rule, row)
    row["after"] = [motion(net,d) for d in tests]
    if mixed:
        # Isolate the effect of one projecting operation on unseen inputs.
        with t.no_grad():
            x=t.nn.functional.normalize(t.randn(2048,8,dtype=t.double,
                generator=t.Generator().manual_seed(seed+5000)),dim=-1)
            a=t.ones(1,len(x),dtype=t.long)
            z=x@env.ops[1]
            pred=net.decoder(net(x,a))
            row["projection_error"]=float((pred-z).square().sum()/(x-z).square().sum())
    if variant in ("learned","folded"):
        row["attenuation"]=net.cell.strength().detach().tolist()
    if continuation is not None:
        continuation(net, train, tests, row)
    return row


if __name__ == "__main__":
    import sys
    t.set_num_threads(1)
    if len(sys.argv)==1:
        for seed in range(64701,64707):
            for cls in (Shared,Reverse):
                env = cls(seed)
                *_,y,z = env.cues(seed+1000)
                assert (t.linalg.matrix_rank(z)==4).all()
                x,_,target=env.batch(seed+2000,0,5,2048)
                print(seed,cls.__name__,float((t.cosine_similarity(x,target)>.8660254).double().mean()))
    else:
        seed=int(sys.argv[1])
        rows=[]
        for reverse in (False,True):
            row=replication(seed,reverse)
            print(seed,reverse,check(row,"common"),max(v["gap"] for v in row["during"]),flush=True)
            rows.append(row)
        Path("runs").mkdir(exist_ok=True)
        Path(f"runs/e04f_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
