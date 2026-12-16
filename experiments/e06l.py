import json
from pathlib import Path
from .long_stream import long_stream,t
from .e06 import run,gates,stream
from .noisy import varied
from atcu.calibrated import Calibrated,Dual


def burst(seed,noise,shared):
    g=t.Generator().manual_seed(seed+40000)
    ref=t.randn(128,generator=g,dtype=t.double)
    e=t.randn(128,3,128,generator=g,dtype=t.double)
    return ref+noise*((e[:,:2]+e[:,2:])/2**.5 if shared else e[:,:2])


def evaluate(name,cls,start,sources,control=Dual):
    t.set_num_threads(1)
    Path("runs").mkdir(exist_ok=True)
    for source in sources:
        rows=[]
        for seed in range(start,start+6):
            for noise in (.01,.03):
                pilot=burst(seed,noise,source==long_stream)
                def factory(rule,d):
                    m=cls(rule,d)
                    m.calibrate(pilot)
                    return m
                a=run(seed,noise,"dense",control,source)
                def baseline(rule,d):
                    m=control(rule,d)
                    if hasattr(m,"calibrate"):
                        m.calibrate(pilot)
                    return m
                b=run(seed,noise,"develop",baseline,source)
                c=run(seed,noise,"develop",factory,source)
                b["arm"]="control"
                rows.extend([a,b,c])
                print(source.__name__,seed,noise,all(gates(b,a)),gates(c,a),
                      c['reads'][-1]['rank'],round(max(max(v["mse"]) for v in c["reads"]),3),flush=True)
        Path(f"runs/{name}_{source.__name__}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":
    evaluate("e06l",Calibrated,67101,[long_stream,stream,varied])
