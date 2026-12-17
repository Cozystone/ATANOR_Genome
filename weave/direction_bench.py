"""Lock data order and report normalized error for each task/order."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch as t
from .direction import Direction
from .comparators import GRU,Selective


def split(d):
    return d[...,:8,:18],d[...,:8,18:],d[...,8:,:18],d[...,8:,18:]


def conventional(x,y,q,name):
    # Nearest observed context by raw sensor distance, no task labels.
    dc = t.cdist(q[...,:16],x[...,:16])
    valid = dc==dc.amin(-1,keepdim=True)
    u,v = x[...,16:],q[...,16:]
    dot = v@u.mT
    if name=='angular':
        idx = dot.masked_fill(~valid,-t.inf).topk(2).indices
        return y[t.arange(len(y))[:,None,None],idx].mean(-2)
    if name=='linear':
        return ((dot*valid)@y)*2/valid.float().sum(-1,keepdim=True)
    if name=='rbf':
        # Unit bandwidth Gaussian on directions within each observed context.
        same = t.cdist(x[...,:16],x[...,:16])==0
        gram = (u@u.mT-1).exp()*same
        return ((dot-1).exp()*valid)@t.linalg.solve(gram+1e-5*t.eye(len(u[0])),y)
    raise ValueError(name)


def score(pred,target):
    return float((pred-target).square().sum()/target.square().sum())


@t.no_grad()
def evaluate(model,d):
    x,y,q,z = split(d)
    def pred(*args):
        return conventional(*args,model) if isinstance(model,str) else model(*args)
    rows = []
    for i in range(2):
        j = 1-i
        before = pred(x[:,i],y[:,i],q[:,i])
        out = pred(t.cat((x[:,i],x[:,j]),1),t.cat((y[:,i],y[:,j]),1),q.flatten(1,2))
        rows.append(dict(first=score(before,z[:,i]),after=score(out[:,:8] if i==0 else out[:,8:],z[:,i]),
                         final=score(out,z.flatten(1,2))))
        if i==0:
            saved = out
    return dict(orders=rows,drift=score(out-saved+z.flatten(1,2),z.flatten(1,2)))


def load():
    data = [t.from_numpy(np.load('runs/direction_'+k+'.npy')).float() for k in ('train','body','internal')]
    scale = data[0][...,18:].square().mean().sqrt()
    for d in data:
        d[...,18:] /= scale
    return data


def run(seed,capped=False):
    t.set_num_threads(1)
    train,body,internal = load()
    rand = t.Generator().manual_seed(seed)
    batches = t.randint(len(train),(512,16),generator=rand)
    flip = t.randint(2,(512,16),generator=rand)
    if capped:
        batches = t.cat((batches,t.randint(len(train),(8192,16),generator=rand)))
        flip = t.cat((flip,t.randint(2,(8192,16),generator=rand)))
    result = {}
    for name,cls in [('weave',Direction),('ridge',lambda:Direction(False)),('gru',GRU),
                     ('mamba_ref',Selective),('angular',None),('linear',None),('rbf',None)]:
        stats = {}
        net = name
        if cls:
            t.manual_seed(seed)
            net = cls()
            opt = t.optim.Adam(net.parameters())
            clock = time.process_time if capped else time.perf_counter
            start = clock()
            steps = 0
            for ids,order in zip(batches,flip):
                sample = train[ids[:,None],t.stack((order,1-order),1)]
                x,y,q,z = split(sample)
                estimate = net(x.flatten(1,2),y.flatten(1,2),q.flatten(1,2))
                loss = (estimate-z.flatten(1,2)).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps += 1
                if capped and clock()-start>=2.:
                    break
            stats.update(steps=steps,seconds=clock()-start,params=sum(p.numel() for p in net.parameters()))
        for domain,d in [('body',body),('internal',internal)]:
            stats[domain] = evaluate(net,d)
        result[name] = stats
    prefix = 'cpu' if capped else 'direction'
    Path(f'runs/{prefix}_{seed}.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    run(int(sys.argv[1]),'--cpu' in sys.argv)
