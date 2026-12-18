"""python experiments/integrated_pair_final.py"""
import time, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch as t
from torch import nn
from torch.nn.functional import normalize
from delay_pair import background,interval,episode,outcome,sign

ROOT=Path('results/integrated_pair')
N=32
I=t.arange(N)

class Net(nn.Module):
    def __init__(self,plastic):
        super().__init__()
        self.gru=nn.GRU(35,8)
        self.read=nn.Linear(8,1)
        self.use=t.tensor(plastic)

    def forward(self,x,seq,state):
        h,F,P,last=state
        inp=seq.new_zeros(len(seq),len(x),self.gru.input_size)
        inp[:,:,:2]=seq
        inp[0,:,2:-1]=x
        inp[0,:,-1]=last
        hs,end=self.gru(inp,h[None])
        # Same weights, previous state and sensory stream. Suppress only current force.
        prev=t.cat((h[None],hs[:-1]),0)
        idle=inp.clone()
        idle[:,:,0]=0
        cell=self.gru
        blank=t._VF.gru_cell(idle.flatten(0,1),prev.flatten(0,1),
                            cell.weight_ih_l0,cell.weight_hh_l0,
                            cell.bias_ih_l0,cell.bias_hh_l0).view_as(hs)
        u=seq[:,:,:1].abs()*(hs-blank)
        r=normalize(u.sum(0).square()-u.square().sum(0),dim=1)
        q=(self.read(r).tanh()-self.read(t.zeros_like(r)).tanh()).flatten()
        g=t.where(q>=0,1.,-1.)
        plain=self.read(hs[-1]).flatten()
        memory=(F*x).sum(1)
        return t.where(self.use,g*memory,plain),end[0],q,memory

    def update(self,x,seq,state,y):
        pred,h,q,mem=self(x,seq,state)
        slow=t.where(self.use,q*mem,pred)
        _,F,P,_=state
        d=t.bmm(P,x.unsqueeze(2)).squeeze(2)
        norm=(x*d).sum(1)
        g=t.where(q>=0,1.,-1.)
        F=F+(g*(y-pred.detach())/norm)[:,None]*d
        P=P-d[:,:,None]*d[:,None,:]/(1+y.square()+norm)[:,None,None]
        return (h,F,P,y),(slow-y).square().mean()

def repeat(state,k):
    return tuple(v.repeat(k,*([1]*(v.ndim-1))) for v in state)

def world(seq,law):
    return outcome(seq[:,:,0].sum(0),law)

@t.no_grad()
def probe(m,state,x,law):
    n,k,_=x.shape
    seq,j=episode(n)
    seq=seq.repeat(1,4*k,1)
    seq[0,:,0]=t.tensor([-1.,-1.,1.,1.]).repeat_interleave(n*k)
    seq[j,:,0]=t.tensor([-1.,1.,-1.,1.]).repeat_interleave(n*k)
    signals=x.transpose(0,1).reshape(k*n,-1).repeat(4,1)
    # Tile lanes inside each object and action combination.
    pred,_,q,mem=m(signals,seq,repeat(state,4*k))
    truth=world(seq,law.T.reshape(-1).repeat(4))
    actual=truth.view(2,2,k,n)
    y=pred.view_as(actual)
    ranks=[]
    for dim in (0,1):
        diff=actual.diff(dim=dim)
        assert (diff.abs()>0).all()
        ranks.append(float(((diff*y.diff(dim=dim)).sign()+1).mean()/2))
    acc=(y*actual>0).float().mean((0,1)).T
    phys=outcome(seq[:,:,0].sum(0),1.)
    return acc,dict(ranks=ranks,trace_sign=float((q*phys>0).float().mean()),
                    trace_abs=float(q.abs().mean()),memory_sign=float((mem*truth*phys>0).float().mean()),
                    signs=acc.tolist(),gap=j-1,delay=len(seq)-j-1)

@t.no_grad()
def survival(m,state,x,law,seed):
    s=t.full((N,),.5);coin=s.clone()
    log=[]
    for j in range(16):
        t.manual_seed(seed+400000+j)
        idx=t.randint(x.size(1),(N,));a=sign(N);random_b=sign(N)
        xx=x[I,idx]
        past=background(interval()+2,N)
        past[0,:,0]=a
        fork=past.repeat(1,2,1)
        fork[-1,:N,0]=-1;fork[-1,N:,0]=1
        score=0
        for _ in range(8):
            seq=t.cat((fork,background(interval(),N).repeat(1,2,1)))
            score=score+m(xx.repeat(2,1),seq,repeat(state,2))[0].view(2,N)
        b=score.argmax(0).float()*2-1
        t.manual_seed(seed+500000+j)
        actual=t.cat((past,background(interval(),N)))
        actual[len(past)-1,:,0]=b
        y=world(actual,law[I,idx])
        updated,_=m.update(xx,actual,state,y)
        state=tuple(t.where((s>0).view(N,*([1]*(v.ndim-1))),v,u) for u,v in zip(state,updated))
        actual[len(past)-1,:,0]=random_b
        random_y=world(actual,law[I,idx])
        s=t.where(s>0,(s+y.sign()*.125).clamp(0,1),s)
        coin=t.where(coin>0,(coin+random_y.sign()*.125).clamp(0,1),coin)
        log.append([int((s>0).sum()),int((coin>0).sum())])
    return log

def run(seed,plastic):
    t.manual_seed(seed);m=Net(plastic)
    assert sum(p.numel() for p in m.parameters())==1089
    opt=t.optim.Adam(m.parameters())
    t.manual_seed(seed+100000)
    x=normalize(t.randn(N,4,32),dim=-1)
    law=(t.randint(2,(N,4)).float()*2-1)*((t.rand(N,4).argsort(1)+1)*.25)
    state=(t.zeros(N,8),t.zeros(N,32),t.eye(32).repeat(N,1,1),t.zeros(N))
    checks=[];log=[];saved=[]
    def pack(v):
        saved.append(v.numel()*v.element_size())
        return v
    for j in range(0,1536,8):
        saved.clear()
        opt.zero_grad(set_to_none=True)
        with t.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
            loss=0
            for i in range(j,j+8):
                if i<512:
                    law[:,:3]*=1-2*(t.rand(N,3)<1/64).float()
                if i%2==0:
                    idx=t.randint(3 if i<512 else 4,(N,))
                    if i==512:idx.fill_(3)
                seq,_=episode(N)
                state,l=m.update(x[I,idx],seq,state,world(seq,law[I,idx]))
                loss=loss+l/8
            loss.backward()
        opt.step()
        state=tuple(v.detach() for v in state)
        log.append([loss.item(),sum(saved)])
        if j+8 in (768,1024,1280,1536):
            with t.random.fork_rng(devices=[]):
                t.manual_seed(seed+200000+j)
                hit,detail=probe(m,state,x,law)
            checks.append(dict(abc=hit[:,:3].mean().item(),novel=hit[:,3].mean().item(),**detail))
    t.manual_seed(seed+300000)
    idx=t.randperm(N)%4
    changed=law.clone();changed[I,idx]*=-1
    seq,_=episode(N)
    with t.no_grad():
        flip_x=x[I,idx]
        target=world(seq,changed[I,idx])
        old_pred,_,q,_=m(flip_x,seq,state)
        new,_=m.update(flip_x,seq,state,target)
        fixed_pred=t.where(q>=0,1.,-1.)*(new[1]*flip_x).sum(1)
        residual=(fixed_pred-target).abs()
        audit=dict(max_error=residual.max().item(),corrected_fraction=float(
            1-residual.sum()/(old_pred-target).abs().sum().clamp_min(1e-12)))
    hit,detail=probe(m,new,x,changed)
    rev=hit[I,idx].mean().item()
    keep=hit[t.arange(4)[None,:]!=idx[:,None]].mean().item()
    life=survival(m,state,x,law,seed)
    metrics=checks[-1]['ranks']+[life[-1][0]/N,rev,keep,min(c['abc'] for c in checks),min(c['novel'] for c in checks)]
    passed=all(v>=u for v,u in zip(metrics,[.9,.9,life[-1][1]/N+.2,.9,.95,.95,.9]))
    return dict(metrics=metrics,write_audit=audit,passed=passed,score=sum(metrics)/7,checks=checks,final=detail,
                law=law.tolist(),flipped=idx.tolist(),survival=life,loss_saved=log)

def pair(seed):
    a=run(seed,True);b=run(seed,False)
    assert a['law']==b['law'] and a['flipped']==b['flipped']
    assert [z[1] for z in a['loss_saved']]==[z[1] for z in b['loss_saved']]
    return dict(seed=seed,integrated=a,gru=b,gap=a['score']-b['score'])

def stage(pool,name,seeds):
    rows=[]
    for v in pool.map(pair,seeds):
        rows.append(v)
        a=v['integrated']
        print(v['seed'],[round(z,3) for z in a['metrics']],a['survival'][-1],a['passed'],flush=True)
    wins=sum(r['gap']>0 for r in rows);n=sum(r['gap']!=0 for r in rows)
    p=min(1.,2*sum(math.comb(n,j) for j in range(min(wins,n-wins)+1))/2**n)
    out=dict(torch=t.__version__,seconds=time.monotonic()-start,wins=wins,p=p,
             gap=sum(r['gap'] for r in rows)/len(rows),passes=sum(r['integrated']['passed'] for r in rows),
             means={arm:[sum(r[arm]['metrics'][i] for r in rows)/len(rows) for i in range(7)] for arm in ['integrated','gru']})
    print(name,out,flush=True)
    (ROOT/('final_'+name+'.json')).write_text(json.dumps(dict(**out,rows=rows),allow_nan=False))
    return out
if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(6) as pool:
        if stage(pool,'screen',range(121001,121007))['passes']>=5:
            r=stage(pool,'heldout',range(122001,122013))
            print('PASS',r['passes']>=10 and r['gap']>=.15 and r['wins']>=10 and r['p']<.05)
