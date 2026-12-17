"""Post hoc one-observation API, equivalence and CPU latency audit."""
import copy
import json
from time import perf_counter_ns
import torch as t
from .core_trajectory import build
from .core_life import ROOT,stream,draw,world,finish


class Online:
    def __init__(self,m,long):
        self.m=m.requires_grad_(True)
        self.opt=t.optim.Adam(m.parameters())
        self.long=long
        self.f=m.fast.clone()
        self.pending=None
        self.losses=[]

    def predict(self,x,u):
        if self.pending is not None:
            raise RuntimeError('observe first')
        h=self.m.features(x,u)
        z=self.m.base.read(h)
        k=self.m.key(h)
        pred=z+k*self.f
        self.pending=z,k,pred
        return pred.detach(),self.m.score(pred).detach()

    def observe(self,index,y,s):
        z,k,pred=self.pending
        self.pending=None
        z,k,pred=(a[:,index:index+1] for a in (z,k,pred))
        old=self.f if self.long else self.f.detach()
        self.f=old+self.m.correction(k,y-z-k*old)
        self.m.fast.copy_(self.f.detach())
        self.losses.append((pred-y).square().mean()+t.nn.functional.binary_cross_entropy_with_logits(
            self.m.base.logits(y),(s-.2)/.6))
        if len(self.losses)==8:
            self.opt.zero_grad()
            t.stack(self.losses).mean().backward()
            self.opt.step()
            self.losses.clear()
            self.f=self.f.detach()


def audit(kind,seed,long):
    m=build(kind,seed)
    m.load_state_dict(t.load(f'runs/trajectory_{kind}_{seed}_{long}.pt',weights_only=True))
    live=Online(m,long)
    ref=copy.deepcopy(m)
    x,u=draw(stream(144000+seed),512)
    times=[]
    records=[]
    for i in range(len(x)):
        a,v=x[i:i+1],u[i:i+1]
        start=perf_counter_ns()
        pred,scores=live.predict(a,v)
        idx=int(scores.argmax())
        mid=perf_counter_ns()
        y=world(a,v[:,idx:idx+1],'A' if i%2 else 'R')
        s=finish(y,v[:,idx:idx+1])
        resume=perf_counter_ns()
        live.observe(idx,y,s)
        times.append((perf_counter_ns()-resume+mid-start)/1e6)
        if i<8:
            records.append((a,v[:,idx:idx+1],y,s,pred[:,idx:idx+1]))
        if i==7:
            a,b,target,store,seen=[t.cat(items,0).reshape(1,8,-1) for items in zip(*records)]
            p,f=ref.sequence(a,b.squeeze(-1),target,ref.fast,long)
            t.testing.assert_close(p,seen,atol=1e-5,rtol=1e-5)
            t.testing.assert_close(f,live.f,atol=1e-5,rtol=1e-5)
            loss=(target-p).square().mean()+t.nn.functional.binary_cross_entropy_with_logits(
                ref.base.logits(target),(store.squeeze(-1)-.2)/.6)
            loss.backward()
            for a,b in zip(m.parameters(),ref.parameters()):
                t.testing.assert_close(a.grad,b.grad,atol=1e-5,rtol=1e-5)
    return t.tensor(times).quantile(t.tensor([.5,.95,1.])).tolist()


if __name__=='__main__':
    t.set_num_threads(1)
    out={str((k,i,b)):audit(k,i,b) for k in ('atcu','gru','mlp') for i in range(1,7) for b in (True,False)}
    print('max p50 p95 peak',list(map(max,zip(*out.values()))))
    (ROOT/'causal.json').write_text(json.dumps(out,indent=2))
