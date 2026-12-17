"""One fixed transfer test. No controller or rollout is scored."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from .response_field import ResponseField,t


def load(scene):
    with np.load(f'runs/interventions{scene}.npz') as data:
        return list(zip(t.from_numpy(data['x']),t.from_numpy(data['y']),strict=True))


def step(net,opt,record):
    x,y = record
    opt.zero_grad(set_to_none=True)
    pred = net(x[:4],y[:4],x[4:])
    (pred-y[4:]).square().mean().backward()
    opt.step()


def score(net,initial,x,y,q,truth):
    axis = t.cat((x,x.new_zeros(1)))
    values = t.cat((y,y.new_zeros(1,y.size(1))))
    axis,idx = axis.sort()
    values = values[idx]
    right = t.searchsorted(axis,q.contiguous()).clamp(1,len(axis)-1)
    frac = (q-axis[right-1])/(axis[right]-axis[right-1])
    guesses = dict(zero=t.zeros_like(truth),
                   linear=t.outer(q,(x@y)/(x@x)),
                   interpolation=t.lerp(values[right-1],values[right],frac[:,None]),
                   random=initial.infer(x,y,q),learned=net.infer(x,y,q))
    return {k:float((truth-v).square().sum()) for k,v in guesses.items()}


def internal(net,opt,record,probe):
    # One whole branch, including Adam moments, is discarded after this test.
    candidate,optimizer = deepcopy((net,opt))
    step(candidate,optimizer,record)
    x,y = probe
    with t.no_grad():
        reference = net(x[:4],y[:4],x[4:])
        branch = deepcopy(net)
        def effect(scale):
            for w,a,b in zip(branch.parameters(),net.parameters(),candidate.parameters(),strict=True):
                w.copy_(t.lerp(a,b,scale))
            return (branch(x[:4],y[:4],x[4:])-reference).flatten()
        scales = x.new_tensor([.2,.4,.6,.8])
        observed = t.stack([effect(s) for s in scales])
        return scales,observed,x.new_ones(1),effect(1.)[None]


def run(seed,train,test):
    t.manual_seed(seed)
    net = ResponseField().double()
    initial = deepcopy(net)
    opt = t.optim.Adam(net.parameters())
    for record in train:
        step(net,opt,record)
    result = {}
    for name in ('physical','internal'):
        rows = []
        for i,(x,y) in enumerate(test):
            args = (x[:4],y[:4],x[4:],y[4:]) if name=='physical' else internal(
                net,opt,test[(i+1)%len(test)],test[i])
            rows.append(score(net,initial,*args))
        total = {k:sum(r[k] for r in rows) for k in rows[0]}
        assert total['zero']>0
        ratios = {k:v/total['zero'] for k,v in total.items()}
        result[name] = dict(ratios=ratios,energy=total['zero'],
                            passed=all(total['learned']<v for k,v in total.items() if k!='learned'),
                            rows=rows)
    return result


if __name__=='__main__':
    t.set_num_threads(1)
    train,test = load(91),load(92)
    data = [run(s,train,test) for s in range(17001,17007)]
    Path('runs/shared.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    for key in data[0]:
        print(key, sum(r[key]['passed'] for r in data),
              {k:float(np.mean([r[key]['ratios'][k] for r in data])) for k in data[0][key]['ratios']})
