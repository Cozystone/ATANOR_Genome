"""Measure retention of tensor storage and per-step latency, not peak RSS."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch as t
from torch import nn
from atcu.stream import Stream


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(295,16)
        self.read = nn.Linear(16,144,bias=False)
        nn.init.zeros_(self.read.weight)
        self.optimizer = t.optim.Adam(self.parameters())
        self.reset_body()

    def reset_body(self):
        self.last = self.velocity = self.h = self.pending = None

    def forecast(self,command):
        h = self.cell(t.cat((self.last,self.velocity,command)),self.h)
        pred = self.last+self.read(h)
        self.pending = h,pred
        return pred.detach().clone()

    def observe(self,x):
        x = x.detach().clone()
        if self.last is None:
            self.last,self.velocity = x,t.zeros_like(x)
            return
        h,pred = self.pending
        self.optimizer.zero_grad(set_to_none=True)
        (pred-x).square().mean().backward()
        self.optimizer.step()
        self.h,self.pending = h.detach(),None
        self.velocity,self.last = x-self.last,x


def memory(net):
    params = list(net.parameters())
    groups = dict(weights=params,gradients=[p.grad for p in params],
                  buffers=list(net.buffers()),history=[net.last,net.velocity,net.h],
                  adam=[v for state in net.optimizer.state.values() for v in state.values()])
    return {k:sum(v.numel()*v.element_size() for v in vs if t.is_tensor(v))
            for k,vs in groups.items()}


class Muted(Stream):
    def forecast(self,command):
        self.fast.zero_()
        return super().forecast(command)


def run(seed,paths,diagnostic=False):
    t.set_num_threads(1)
    t.manual_seed(seed)
    nets = dict(port=Stream(144,7))
    t.manual_seed(seed)
    nets['gru'] = GRU()
    if diagnostic:
        t.manual_seed(seed)
        nets = dict(muted=Muted(144,7))
    data = []
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            cmd = t.from_numpy(f['cmd']).float()
            rgb = t.from_numpy(f['rgb']).permute(0,3,1,2).float()/255
        x = nn.functional.adaptive_avg_pool2d(rgb,(6,8)).flatten(1)
        assert len(cmd)==len(x)>1
        row = dict(n=len(x)-1,copy=(x[1:]-x[:-1]).square().double().mean().item())
        for name in (list(nets) if seed%2 else list(nets)[::-1]):
            net = nets[name]
            net.reset_body()
            net.observe(x[0])
            errors,times = [],[]
            for i in range(1,len(x)):
                start = perf_counter_ns()
                pred = net.forecast(cmd[i])
                net.observe(x[i])
                times.append((perf_counter_ns()-start)/1e6)
                errors.append((pred-x[i]).square().mean().item())
            row[name] = dict(mse=float(np.mean(errors)),p95_ms=float(np.percentile(times,95)),
                             bytes=memory(net))
        data.append(row)
    return data


if __name__=='__main__':
    seed = int(sys.argv[1])
    Path('runs').mkdir(exist_ok=True)
    mute = sys.argv[2]=='--mute'
    prefix = 'mute' if mute else 'body'
    rows = run(seed,sys.argv[3:] if mute else sys.argv[2:],mute)
    Path(f'runs/{prefix}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
