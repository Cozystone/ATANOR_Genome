"""Paired interventions. Run python experiments/delay_pair.py from repository root."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import json,time,math
import torch as t
from torch import nn
from delay32 import sign

ROOT=Path('results/delay_pair')
ARMS=('second','gru','sum','decay')
def interval():
    return int(t.randint(16,33,()))
def background(k,n):
    s=t.rand(k,n,2)*2-1
    s[:,:,0]=sign(k*n).view(k,n)*.01
    return s
def episode(n):
    j=interval()+1
    seq=background(j+1+interval(),n)
    seq[0,:,0]=sign(n)
    seq[j,:,0]=sign(n)
    return seq,j
def outcome(displacement,pol):
    return ((displacement.abs()>1).float()*2-1)*pol

class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.gru=nn.GRU(2,8)
        self.read=nn.Linear(8,1)
        self.mask=t.eye(4)[ARMS.index(mode),:,None,None]
    def forward(self,seq):
        hs,_=self.gru(seq)
        act=seq[:,:,:1].abs()
        decay=t.exp(-t.arange(len(seq)-1,-1,-1)/32.)[:,None,None]
        # Matched operation graph: inactive paths have zero influence and gradient.
        r=t.stack(((act*hs).sum(0).square(),hs[-1],hs.sum(0),(decay*act*hs).sum(0)))
        return self.read((r*self.mask).sum(0)).flatten()

def train(seed,arm):
    t.manual_seed(seed)
    m=Net(arm)
    assert sum(p.numel() for p in m.parameters())==297
    opt=t.optim.Adam(m.parameters())
    t.manual_seed(1000000+seed)
    pol=sign(1)
    losses=[];saved={};lengths=[]
    for _ in range(384):
        seq,j=episode(32)
        k=len(seq);lengths.append([j,k])
        def pack(z):
            saved[k]+=z.element_size()*z.numel()
            return z
        fresh=k not in saved
        saved.setdefault(k,0)
        opt.zero_grad(set_to_none=True)
        with t.autograd.graph.saved_tensors_hooks(pack,lambda z:z) if fresh else nullcontext():
            pred=m(seq)
            change=outcome(seq[:,:,0].sum(0),pol)*.125
            loss=(pred-change).square().mean()
            loss.backward()
        opt.step()
        losses.append(loss.item())
    return m,pol,dict(loss=losses,saved=saved,lengths=lengths)

@t.no_grad()
def test(m,seed,pol):
    n=256
    body=t.full((n,),.5);coin=body.clone()
    raw=[];hits=t.zeros(2,dtype=t.float64)
    for turn in range(16):
        t.manual_seed(seed+2000000+turn)
        j=interval()+1
        past=background(j+1,n)
        a=sign(n);random_b=sign(n)
        # Shared exogenous past. First-action counterfactual is retrospective.
        # No actual future or final outcome is used to pick the second pulse.
        prefix=past.repeat(1,4,1)
        prefix[0,:,0]=t.tensor([-1.,-1.,1.,1.]).repeat_interleave(n)
        prefix[j,:,0]=t.tensor([-1.,1.,-1.,1.]).repeat_interleave(n)
        pred=0
        for _ in range(8):
            tail=background(interval(),n).repeat(1,4,1)
            pred=pred+m(t.cat((prefix,tail))).reshape(2,2,n)
        pred=pred/8
        ids=t.arange(n);row=(a>0).long()
        b=pred[row,:,ids].argmax(1).float()*2-1
        t.manual_seed(seed+3000000+turn)
        real=background(interval(),n)
        displacement=prefix[:,:,0].sum(0).reshape(2,2,n)+real[:,:,0].sum(0)
        target=outcome(displacement,pol)
        scores=[]
        for axis in [0,1]:
            diff=target.diff(dim=axis)
            assert (diff.abs()==2).all()
            scores.append(((pred.diff(dim=axis)*diff).sign()+1).mean().item()/2)
        hits+=t.tensor(scores)
        # Separate fixed-size intervention panel; dead lanes excluded from survival.
        before=int((body>0).sum())
        def update(s,action):
            return t.where(s>0,(s+.125*target[row,(action>0).long(),ids]).clamp(0,1),s)
        body=update(body,b);coin=update(coin,random_b)
        raw.append(dict(gap=j-1,delay=len(real),rank=scores,alive_before=before,
                        alive=int((body>0).sum()),coin=int((coin>0).sum()),
                        predicted_means=pred.mean(2).tolist()))
    return dict(first=float(hits[0]/16),second=float(hits[1]/16),accuracy=float(hits.mean()/16),
                survival=float((body>0).float().mean()),coin=float((coin>0).float().mean()),raw=raw)

def run(seed):
    out=dict(seed=seed)
    for arm in ARMS:
        m,p,data=train(seed,arm)
        out[arm]=dict(**test(m,seed,p),**data,polarity=int(p.item()))
        for k in ('lengths','saved','coin','polarity'):
            assert out[arm][k]==out['second'][k]
    r=out['second']
    out['pass']=min(r['first'],r['second'])>=.9 and r['survival']-r['coin']>=.2
    out['gap']=r['accuracy']-out['gru']['accuracy']
    return out

def stage(pool,name,seeds):
    rows=[]
    for r in pool.map(run,seeds):
        rows.append(r)
        print(r['seed'],*[round(r[k]['accuracy'],4) for k in ARMS],r['second']['survival'],r['second']['coin'],r['pass'],flush=True)
    means={a:{k:sum(r[a][k] for r in rows)/len(rows) for k in ('first','second','accuracy','survival','coin')} for a in ARMS}
    out=dict(torch=t.__version__,passes=sum(r['pass'] for r in rows),wins=sum(r['gap']>0 for r in rows),
             gap=sum(r['gap'] for r in rows)/len(rows),means=means,seconds=time.monotonic()-start)
    print(out,flush=True)
    (ROOT/(name+'.json')).write_text(json.dumps(dict(**out,rows=rows),allow_nan=False))
    return out
if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(6) as pool:
        if stage(pool,'screen',range(101001,101007))['passes']>=5:
            v=stage(pool,'heldout',range(102001,102013))
            print('pass',v['passes']>=10 and v['gap']>=.15 and v['wins']>=10 and max(v['means'][a]['accuracy'] for a in ('sum','decay'))<=.6)
