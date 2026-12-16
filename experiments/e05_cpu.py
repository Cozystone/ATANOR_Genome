"""Per-write timing. Run without concurrent training."""
import json
from pathlib import Path
from time import perf_counter_ns
import torch as t
from .e04 import fast
from atcu.span import Span


@t.inference_mode()
def trial(d, k):
    gen = t.Generator().manual_seed(65100+d+k)
    basis = t.linalg.qr(t.randn(d,k,generator=gen,dtype=t.double)).Q
    x = t.nn.functional.normalize(t.randn(k+24,k,generator=gen,dtype=t.double)@basis.T)
    y = (t.randint(2,(len(x),),generator=gen)*2-1).double()
    base = fast(62101)
    rules = [base,Span(base)]
    states = [r.blank(x[:1]) for r in rules]
    timings = [[],[]]
    gap = 0.
    for i in range(len(x)):
        xi, yi = x[i:i+1], y[i:i+1]
        for j in (i%2,1-i%2):
            start = perf_counter_ns()
            states[j] = rules[j].observe(states[j],xi,yi)
            elapsed = perf_counter_ns()-start
            if i >= k+3:
                timings[j].append(elapsed/1000)
        gap = max(gap,float((states[0][0]-states[1][0]).abs().max()))
    assert states[1][1].size(-1)==k
    return dict(width=d,rank=k,gap=gap,bytes=[sum(a.nbytes for a in s) for s in states],
                median_us=[sorted(a)[10] for a in timings],
                p95_us=[sorted(a)[19] for a in timings],samples_us=timings)


if __name__=="__main__":
    t.set_num_threads(1)
    rows = []
    for d,k in [(d,8) for d in (8,32,128,512,1024)]+[(128,128)]:
        row=trial(d,k)
        rows.append(row)
        print(d,k,row["gap"],row["median_us"],row["bytes"])
    Path("runs").mkdir(exist_ok=True)
    Path("runs/e05_cpu.json").write_text(json.dumps(dict(torch=t.__version__,rows=rows))+"\n")
