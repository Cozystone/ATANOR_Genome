from .neural import Weave
from copy import deepcopy
import torch as t
import numpy as np
import json
from pathlib import Path
import sys


def run(seed,h,paths,variant=None):
    t.manual_seed(seed)
    from .temporal import TemporalWeave
    base = Weave(7*h) if variant is None else TemporalWeave(7*h,variant)
    nets = {name:deepcopy(base) for name in ('issued','zero','stale')}
    opts = {name:t.optim.Adam(net.parameters()) for name,net in nets.items()}
    rows = []
    for path in paths:
        with np.load(path) as f:
            a = t.from_numpy(f['cmd']).float()
            x = t.from_numpy(f['rgb']).permute(0,3,1,2).float()/255
        x = t.nn.functional.adaptive_avg_pool2d(x,(6,8)).permute(0,2,3,1)
        errors = dict.fromkeys([*nets,'copy','velocity'],0.)
        indices = range(int(h>1),len(x)-h,1 if h==1 else h+1)
        for i in indices:
            cmd = a[i+1:i+h+1].reshape(1,-1)
            inputs = dict(issued=cmd,zero=t.zeros_like(cmd),stale=a[i:i+h].reshape(1,-1))
            prior = () if variant is None else (x[max(0,i-1)][None],)
            forecasts = {k:net(x[i:i+1],inputs[k],*prior)[0] for k,net in nets.items()}
            forecasts.update(copy=x[i],velocity=x[i]+h*(x[i]-x[max(i-1,0)]))
            for k,pred in forecasts.items():
                loss = (pred-x[i+h]).square().mean()
                errors[k] += loss.item()
                if k in opts:
                    opts[k].zero_grad(set_to_none=True)
                    loss.backward()
                    opts[k].step()
        rows.append({k:v/len(indices) for k,v in errors.items()})
    return rows


if __name__=='__main__':
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    rows = {h:run(seed,h,sys.argv[2:]) for h in (1,9)}
    Path(f'runs/transfer_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
