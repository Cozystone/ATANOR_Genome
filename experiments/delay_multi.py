"""Run python experiments/delay_multi.py from the repository root."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import torch as t
from torch import nn
import json, time, math
from delay32 import contact, sign, world
ROOT=Path("results/delay_multi")

def stream(x,a,noise):
    # Only the initial cue is transient. No outcome, delay or task label channel.
    k=int(t.randint(16,33,()))
    seq=t.zeros(k+1,len(x),3)
    seq[0,:,0]=x
    seq[0,:,1]=a
    seq[0,:,2]=noise
    seq[1:,:,1]=sign(k*len(x)).view(k,-1)
    seq[1:,:,2]=t.rand(k,len(x))*2-1
    return seq

class Predictor(nn.Module):
    def __init__(self,trace):
        super().__init__()
        self.gru=nn.GRU(3,8)
        self.read=nn.Linear(8,1)
        self.trace=t.tensor(trace)
    def forward(self,seq,h):
        states,end=self.gru(seq,h)
        last=(t.arange(len(seq))==len(seq)-1).float()[:,None]
        weight=t.where(self.trace,seq[:,:,1].abs(),last)
        return self.read((states*weight[:,:,None]).sum(0)).flatten(),end

@t.no_grad()
def decide(model,x,noise,h):
    # Same simulated noise and auxiliary actions for the two alternatives.
    total=0
    for _ in range(8):
        seq=stream(x,-t.ones_like(x),noise)
        seq=seq.repeat(1,2,1)
        seq[0,len(x):,1]=1
        total=total+model(seq,h.repeat(1,2,1))[0].view(2,-1)
    return (total/8).argmax(0).float()*2-1

def run(seed,trace):
    t.manual_seed(seed)
    model=Predictor(trace)
    assert sum(p.numel() for p in model.parameters())==321
    opt=t.optim.Adam(model.parameters())
    t.manual_seed(seed+100000)
    pol=sign(1)
    h=t.zeros(1,32,8);s=t.full((32,),.5)
    saved={};losses=[];lengths=[]
    for j in range(1536):
        x,a=world(32)
        seq=stream(x,a,t.rand(32)*2-1)
        k=len(seq)-1
        lengths.append(k)
        def pack(z):
            saved[k]+=z.numel()*z.element_size()
            return z
        measure=k not in saved
        saved.setdefault(k,0)
        opt.zero_grad(set_to_none=True)
        with t.autograd.graph.saved_tensors_hooks(pack,lambda z:z) if measure else nullcontext():
            est,end=model(seq,h)
            future=contact(s,x,a,pol)
            loss=(est-(future-s)).square().mean()
            loss.backward()
        opt.step()
        losses.append(loss.item())
        h=end.detach()*(future>0)[None,:,None]
        s=t.where(future>0,future,.5)
    h=t.zeros(1,256,8);s=t.full((256,),.5);coin=s.clone()
    counts=[]
    with t.no_grad():
        for j in range(16):
            t.manual_seed(seed+200000+j)
            x,rand=world(256);noise=t.rand(256)*2-1
            pred=decide(model,x,noise,h)
            # Independent real future generated only after action selection.
            t.manual_seed(seed+300000+j)
            seq=stream(x,pred,noise)
            _,end=model(seq,h)
            alive=s>0
            h=t.where(alive[None,:,None],end,h)
            new=contact(s,x,pred,pol)
            counts.append([len(seq)-1,int(((new>=s)&alive).sum()),int(alive.sum())])
            s=t.where(alive,new,s)
            coin=t.where(coin>0,contact(coin,x,rand,pol),coin)
    return dict(accuracy=sum(v[1] for v in counts)/sum(v[2] for v in counts),
                survival=float((s>0).float().mean()),coin=float((coin>0).float().mean()),
                counts=counts,polarity=int(pol.item()),saved_bytes_including_aliases=saved,
                train_lengths=lengths,loss=losses)

def pair(seed):
    a=run(seed,False);b=run(seed,True)
    for k in ['saved_bytes_including_aliases','train_lengths','coin','polarity']:
        assert a[k]==b[k]
    assert len(a['saved_bytes_including_aliases'])==17
    passed=b['accuracy']>=.90 and b['survival']-b['coin']>=.20
    return dict(seed=seed,trace=b,gru=a,passed=passed,gap=b['accuracy']-a['accuracy'])

def stage(pool,name,seeds):
    rows=[]
    for r in pool.map(pair,seeds):
        rows.append(r)
        print(r['seed'],*[round(r[m][k],4) for m in ['trace','gru'] for k in ['accuracy','survival']],r['trace']['coin'],r['passed'],flush=True)
    n=len(rows);wins=sum(r['gap']>0 for r in rows)
    out=dict(torch=t.__version__,passes=sum(r['passed'] for r in rows),wins=wins,
             gap=sum(r['gap'] for r in rows)/n,
             sign_p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n,
             results=rows)
    print(name,out['passes'],wins,out['gap'],time.monotonic()-start,flush=True)
    (ROOT/(name+'.json')).write_text(json.dumps(out,allow_nan=False))
    return out
if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(4) as pool:
        if stage(pool,'screen',range(81001,81007))['passes']>=5:
            v=stage(pool,'heldout',range(91001,91013))
            print('pass',v['passes']>=10 and v['gap']>=.15 and v['wins']>=10)
