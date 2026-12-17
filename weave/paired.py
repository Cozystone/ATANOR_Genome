import json
from pathlib import Path
import torch as t
import numpy as np
from .neural import Weave
from .field import Field


def read(seed):
    with np.load(f'runs/head{seed}.npz') as f:
        return tuple(t.tensor(f[f'arr_{i}'],dtype=t.float32) for i in range(4))


def score(x,y,z,a,b,zero):
    def mse(u,v):
        return (u-v).square().flatten(1).mean(1)
    truth = (mse(a,y)+mse(b,z))/2
    wrong = (mse(b,y)+mse(a,z))/2
    return dict(issued=truth.mean().item(),swap=wrong.mean().item(),
                zero=((mse(zero,y)+mse(zero,z))/2).mean().item(),
                copy=((mse(x,y)+mse(x,z))/2).mean().item(),
                paired=(truth<wrong).float().mean().item())


def fit(seed,train,test,variant=None):
    t.manual_seed(seed)
    from .temporal import TemporalWeave
    net = Weave(1) if variant is None else TemporalWeave(1,variant)
    opt = t.optim.Adam(net.parameters())
    for frame,cmd,target in zip(*train,strict=True):
        pred = net(frame[None],cmd.reshape(1,1))
        opt.zero_grad(set_to_none=True)
        (pred-target).square().mean().backward()
        opt.step()
    with t.no_grad():
        x,u,y,z = test
        return score(x,y,z,*(net(x,(u*s)[:,None]) for s in (1,-1,0)))


def ridge(train,test):
    net = Field(1,1)
    def design(x,u):
        return net.design(x,x,u.reshape(1,1))
    for x,u,y in zip(*train,strict=True):
        net.learn(design(x,u),x,y)
    x,u,y,z = test
    def pred(s):
        return t.stack([net.predict(design(i,j*s),i) for i,j in zip(x,u)])
    return score(x,y,z,pred(1),pred(-1),pred(0))


if __name__=='__main__':
    t.set_num_threads(1)
    train,test = read(71)[:3],read(72)
    data = {'ridge':ridge(train,test)}
    for seed in range(17001,17007):
        data[seed] = fit(seed,train,test)
    print(data)
    Path('runs/paired.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
