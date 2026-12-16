"""Use a single stream, one CPU thread and the same exposure pairs for each arm."""
from pathlib import Path
import json
from time import perf_counter_ns
import torch as t
from .noisy import stream
from .e04 import fast
from atcu.span import Span
from atcu.develop import Develop


@t.inference_mode()
def run(seed, noise, arm, cls=Develop, source=stream):
    rule=fast(62101+(seed-66001)%3)
    model=cls(rule,128)
    if arm=="span":
        rule=Span(rule)
    state=rule.blank(t.zeros(1,128,dtype=t.double)) if arm!="develop" else None
    times=[]
    reads=[]
    for i,(pair,v,probe) in enumerate(source(seed,noise)):
        start=perf_counter_ns()
        if arm=="develop":
            model.observe(pair,v)
        else:
            state=rule.observe(state,pair.mean(0)[None],v[None])
        times.append((perf_counter_ns()-start)/1000)
        if probe:
            q,y,_,cycle=probe
            w=getattr(model,"w",None) if state is None else state[0][0]
            pred=model.predict(q) if state is None and hasattr(model,"predict") else q@w
            rank=model.q.size(1) if state is None else state[1].size(-1)
            reads.append(dict(step=i+1,n=len(y),cycle=cycle,rank=rank,
                mse=(pred-y[:,None]).square().mean(1).tolist(),
                acc=(pred*y[:,None]>0).double().mean(1).tolist()))
    size=sum(a.nbytes for a in (model.tensors() if state is None else state))
    if state is None and hasattr(model,"energy"):
        size+=16
    return dict(seed=seed,noise=noise,arm=arm,reads=reads,bytes=size,
                median_us=sorted(times[-192:])[96],p95_us=sorted(times[-192:])[182])


def gates(r,ref):
    a=r["reads"]
    ranks=[d["rank"] for d in a[3::4]]
    return [all(max(d["mse"])<=.10 and min(d["acc"])>=.95 for d in a),
            all(d["rank"]<=2*d["n"] for d in a) and ranks[0]<ranks[1]<ranks[2],
            r["bytes"]<=ref["bytes"]/4,r["median_us"]<ref["median_us"]]


def experiment(name,cls,source,start):
    t.set_num_threads(1)
    rows=[]
    for noise in (.01,.03):
        for seed in range(start,start+6):
            ref=run(seed,noise,"dense",cls,source)
            r=run(seed,noise,"develop",cls,source)
            rows.extend([ref,r])
            if seed==start:
                rows.append(run(seed,noise,"span",cls,source))
            print(seed,noise,gates(r,ref),[a["rank"] for a in r["reads"][3::4]],
                  round(max(max(d["mse"]) for d in r["reads"]),3),flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{name}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":
    experiment("e06",Develop,stream,66001)
