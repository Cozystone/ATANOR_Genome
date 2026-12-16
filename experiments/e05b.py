import json
from pathlib import Path
from time import perf_counter_ns
import torch as t
from atcu.attenuation import Folded
from atcu.deploy import sensory_cell


@t.inference_mode()
def trial(seed,d):
    t.manual_seed(seed)
    cell = Folded(4,d).double()
    cell.v.normal_(std=d**-.5)
    cell.amount.uniform_(-1,1)
    frame = t.linalg.qr(t.randn(d,d,dtype=t.double)).Q
    start = perf_counter_ns()
    direct = sensory_cell(cell,frame)
    compile_us = (perf_counter_ns()-start)/1000
    x = t.nn.functional.normalize(t.randn(128,d,dtype=t.double))
    acts = t.randint(4,(32,len(x)))
    a,b,c = x@frame,x,x
    for u in acts:
        a,b,c = cell(a,u),direct(b,u),cell(c,u)
    ref = a@frame.T
    gap = float((ref-b).abs().max())
    negative = float((ref-c).abs().max())
    inputs = x[:1]
    action = acts[0,:1]
    fn = (lambda: cell(inputs@frame,action)@frame.T, lambda: direct(inputs,action))
    times = [[],[]]
    for i in range(111):
        for j in (i%2,1-i%2):
            start = perf_counter_ns()
            fn[j]()
            elapsed = perf_counter_ns()-start
            if i>=10:
                times[j].append(elapsed/1000)
    return dict(seed=seed,width=d,gap=gap,negative=negative,compile_us=compile_us,
                median_us=[sorted(v)[50] for v in times],
                p95_us=[sorted(v)[95] for v in times],samples_us=times)


if __name__=="__main__":
    t.set_num_threads(1)
    rows = [trial(s,d) for d in (8,128,512) for s in range(65201,65207)]
    print(max(r["gap"] for r in rows),min(r["negative"] for r in rows))
    for d in (8,128,512):
        print(d,[r["median_us"] for r in rows if r["width"]==d])
    Path("runs").mkdir(exist_ok=True)
    Path("runs/e05b.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
