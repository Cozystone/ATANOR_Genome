import json
import sys
from pathlib import Path
from time import perf_counter
import torch as t
import numpy as np
from .field import Field


def run(paths,horizon,bins):
    t.set_num_threads(1)
    models = {}
    rows = []
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            a = t.from_numpy(data['cmd']).double()
            raw = t.from_numpy(data['rgb']).permute(0,3,1,2).float()/255
        x = t.nn.functional.adaptive_avg_pool2d(raw,(6,8)).permute(0,2,3,1).double()
        assert len(x)==len(a)>horizon
        if not models:
            models = {name:Field(a.size(1),bins) for name in ('issued','zero','stale')}
        errors = dict.fromkeys(['copy','velocity',*models],0.)
        times = []
        stride = 1 if horizon==1 else horizon+1
        for i in range(int(horizon>1),len(x)-horizon,stride):
            current,previous = x[i],x[max(0,i-1)]
            end = i+horizon
            length = max(horizon,bins)
            window = a[max(0,end-length):end+1]
            window = t.nn.functional.pad(window,(0,0,length+1-len(window),0))
            commands = dict(issued=window[1:],zero=t.zeros_like(window[1:]),stale=window[:-1])
            preds = dict(copy=current,velocity=current+horizon*(current-previous))
            designs = {}
            for name,net in models.items():
                start = perf_counter()
                designs[name] = net.design(previous,current,commands[name])
                preds[name] = net.predict(designs[name],current)
                if name=='issued':
                    elapsed = perf_counter()-start
            outcome = x[end]
            for name,pred in preds.items():
                errors[name] += (pred-outcome).square().mean().item()
            for name,net in models.items():
                start = perf_counter()
                net.learn(designs[name],current,outcome)
                if name=='issued':
                    times.append((elapsed+perf_counter()-start)*1000)
        rows.append(dict(n=len(times),mse={k:v/len(times) for k,v in errors.items()},
                         p95_ms=float(np.percentile(times,95)),
                         bytes=sum(v.numel()*v.element_size() for v in
                                   (net.gram,net.cross,net.weight))))
    return rows


if __name__=='__main__':
    h,b = map(int,sys.argv[1:3])
    rows = run(sys.argv[3:],h,b)
    print(rows)
    Path('runs').mkdir(exist_ok=True)
    Path(f'runs/weave_{h}_{b}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
