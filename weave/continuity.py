from .plastic import Plastic,t
import numpy as np
import sys,json
from pathlib import Path


def data(path):
    with np.load(path) as f:
        x = t.from_numpy(f['rgb']).permute(0,3,1,2).float()/255
        u = t.from_numpy(f['cmd']).float()
    x = t.nn.functional.adaptive_avg_pool2d(x,(6,8)).permute(0,2,3,1)
    cut = len(x)*3//4
    return (x[:cut],u[:cut]),(x[cut:],u[cut:])


def grow(net,opt,seq):
    x,u = seq
    for i in range(1,len(x)):
        pred,key = net.response(x[i-1:i],u[i:i+1],x[max(i-2,0)][None])
        err = x[i:i+1]-pred
        opt.zero_grad(set_to_none=True)
        err.square().mean().backward()
        opt.step()
        net.adapt(key,err)


@t.no_grad()
def read(net,seq,wipe=False):
    x,u = seq
    prior = t.cat((x[:1],x[:-2]))
    pred,_ = net.response(x[:-1],u[1:],prior,wipe)
    return (pred-x[1:]).square().mean().item()


def trial(seed,mode,sets):
    t.manual_seed(seed)
    net = Plastic(7,mode)
    opt = t.optim.Adam(net.parameters())
    rows = []
    for train,_ in sets:
        grow(net,opt,train)
        rows.append(dict(score=[read(net,test) for _,test in sets],
                         wipe=[read(net,test,True) for _,test in sets]))
    return rows


def port(seed,sets,horizon=0):
    from atcu.stream import Stream
    from copy import deepcopy
    t.manual_seed(seed)
    net = Stream(144,7)

    def replay(body,seq,train):
        x,u = seq
        x = x.permute(0,3,1,2).flatten(1)
        body.reset_body()
        body.observe(x[0])
        errors = []
        losses = []
        for i in range(1,len(x)):
            pred = body.forecast(u[i])
            errors.append((pred-x[i]).square().mean().item())
            if train and horizon:
                key,output = body.pending
                residual = x[i]-output
                losses.append(residual.square().mean())
                body.h = key if horizon==9 else key.detach()
                body.pending = None
                body.velocity,body.last = x[i]-body.last,x[i]
                with t.no_grad():
                    z = key.double()
                    d = body.inverse@z
                    gain = d/(1+z@d)
                    body.inverse.sub_(t.outer(gain,d))
                    body.fast.add_(t.outer(gain,residual.double()))
                if len(losses)==9 or i==len(x)-1:
                    body.optimizer.zero_grad(set_to_none=True)
                    t.stack(losses).mean().backward()
                    body.optimizer.step()
                    losses.clear()
                    body.h = body.h.detach()
            elif train:
                body.observe(x[i])
            else:
                body.h = body.pending[0].detach()
                body.pending = None
                body.velocity,body.last = x[i]-body.last,x[i]
        return sum(errors)/len(errors)

    rows = []
    for train,_ in sets:
        replay(net,train,True)
        with t.no_grad():
            rows.append(dict(score=[replay(deepcopy(net),test,False) for _,test in sets]))
    return rows


if __name__=='__main__':
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    sets = list(map(data,sys.argv[2:4]))
    for mode in sys.argv[4:]:
        if mode.startswith("reverse_"):
            result = trial(seed,mode[8:],sets[::-1])
        else:
            result = port(seed,sets,int(mode[4:] or 0)) if mode.startswith('port') else trial(seed,mode,sets)
        Path(f'runs/keep_{mode}_{seed}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
