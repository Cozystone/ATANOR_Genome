"""Run from repository root: python experiments/delay32.py"""
import time, json, math
from pathlib import Path
import torch as t
from torch import nn
import numpy as np

t.set_num_threads(1)
t.backends.mkldnn.enabled=False
ROOT=Path('results/delay32')
T=32
def sign(n):
    return t.randint(2,(n,)).float()*2-1

def world(n):
    return sign(n)*(.25+.75*t.rand(n)),sign(n)

def contact(s,x,a,polarity):
    # World only. No outcome is passed into the 32 intervening steps.
    return (s+.125*(x*a*polarity).sign()).clamp(0,1)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.GRU(2,8)
        self.read=nn.Linear(8,1)

    def forward(self,x,a,h,trace,native=False):
        seq=x.new_zeros(T+1,len(x),2)
        seq[0,:,0]=x
        seq[0,:,1]=a
        hs,end=self.cell(seq,h)
        if native:
            return self.read(hs[-1]).flatten(),end
        # Exact unroll of e_t = decay * e_prev + |a_t| h_t.
        # Same constant tensor shapes and reduction for last-state GRU.
        powers=t.exp(-t.arange(T,-1,-1,dtype=x.dtype)/T)
        motor=seq[:,:,1].abs()
        last=(t.arange(T+1)==T).float()[:,None]
        coeff=t.where(t.tensor(trace),powers[:,None]*motor,last)
        read=(coeff[:,:,None]*hs).sum(0)
        return self.read(read).flatten(),end

def run(seed,trace,native=False):
    t.manual_seed(seed)
    model=Model()
    assert sum(p.numel() for p in model.parameters())==297
    opt=t.optim.Adam(model.parameters())
    t.manual_seed(seed+100000)
    polarity=sign(1)
    h=t.zeros(1,32,8)
    s=t.full((32,),.5)
    train_ms=[];saved=[];losses=[]
    def pack(z):
        saved.append(z.numel()*z.element_size())
        return z
    for j in range(256):
        x,a=world(32)
        begin=time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        with t.autograd.graph.saved_tensors_hooks(pack,lambda z:z) if j==0 else nullcontext():
            estimate,next_h=model(x,a,h,trace,native)
            future=contact(s,x,a,polarity)
            loss=(estimate-(future-s)).square().mean()
            loss.backward()
        opt.step()
        train_ms.append((time.perf_counter_ns()-begin)/1e6)
        losses.append(loss.item())
        h=next_h.detach()*(future>0)[None,:,None]
        s=t.where(future>0,future,.5)
    t.manual_seed(seed+200000)
    h=t.zeros(1,256,8)
    s=t.full((256,),.5);coin=s.clone()
    counts=[];latency=[]
    with t.no_grad():
        for j in range(16):
            x,rand=world(256)
            # Inactive lanes do not contribute decisions or outcomes.
            ids=t.where(s>0)[0]
            a=t.ones(len(ids))
            actions=t.cat((-a,a))
            val,states=model(x[ids].repeat(2),actions,h[:,ids].repeat(1,2,1),trace,native)
            chosen=val.view(2,-1).argmax(0)*len(ids)+t.arange(len(ids))
            h[:,ids]=states[:,chosen]
            new=contact(s[ids],x[ids],actions[chosen],polarity)
            counts.append([int((new>=s[ids]).sum()),len(ids)])
            s[ids]=new
            coin=t.where(coin>0,contact(coin,x,rand,polarity),coin)
        for _ in range(64):
            st=time.perf_counter_ns()
            model(x[:1].repeat(2),t.tensor([-1.,1.]),h[:,:1].repeat(1,2,1),trace,native)[0].argmax()
            latency.append((time.perf_counter_ns()-st)/1e6)
    good,n=np.sum(counts,axis=0)
    return dict(accuracy=float(good/n),survival=float((s>0).float().mean()),
                coin=float((coin>0).float().mean()),counts=counts,polarity=int(polarity.item()),
                saved_bytes_including_aliases=sum(saved),loss=losses,
                batch_p95_ms=float(np.percentile(train_ms,95)),decision_p95_ms=float(np.percentile(latency,95)))

def stage(name,seeds):
    results=[]
    for seed in seeds:
        base=run(seed,False)
        trial=run(seed,True)
        assert trial['saved_bytes_including_aliases']==base['saved_bytes_including_aliases']
        assert trial['coin']==base['coin']
        passed=trial['accuracy']>=.9 and trial['survival']-trial['coin']>=.2 and trial['accuracy']-base['accuracy']>=.1
        results.append(dict(seed=seed,gru=base,trace=trial,passed=passed))
        print(seed,*(round(z,4) for z in (trial['accuracy'],base['accuracy'],trial['survival'],base['survival'],trial['coin'])),passed,flush=True)
        if time.monotonic()-start>590:raise TimeoutError()
    (ROOT/(name+'.json')).write_text(json.dumps(dict(torch=t.__version__,results=results),indent=1))
    return sum(r['passed'] for r in results)
if __name__=='__main__':
    from contextlib import nullcontext
    start=time.monotonic()
    if stage('screen',range(62001,62007))>=5:
        print('held out',stage('heldout',range(73001,73013)))
    print(time.monotonic()-start)
