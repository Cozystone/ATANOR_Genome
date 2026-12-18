"""Run python experiments/independent4_final.py. No task index reaches the model."""
import math,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch as t
from torch import nn
from torch.nn.functional import normalize
t.set_num_threads(1)
N=64
I=t.arange(N)
ROOT=Path('results/independent4')

class Model(nn.Module):
    def __init__(self,plastic):
        super().__init__()
        self.gru=nn.GRUCell(130,16)
        self.read=nn.Linear(16,1)
        self.active=t.tensor(plastic)

    def forward(self,x,state):
        h,last,f,m,P=state
        z=self.gru(t.cat((x,last,f,m),1),h)
        base=self.read(z).flatten()
        return z,base+t.where(self.active,(x*f).sum(1),0.)

    def ingest(self,x,y,state):
        h,last,f,m,P=state
        z,p=self(x,state)
        with t.no_grad():
            e=y-p
            v=(m+x.square())*.5
            # Inverse activity statistic. Weak outcomes count more per exposure.
            # P is also computed on the matched GRU arm but cannot affect its outputs.
            d=t.bmm(P,x.unsqueeze(2)).squeeze(2)
            denom=1+y.square()+(x*d).sum(1)
            P=P-d[:,:,None]*d[:,None,:]/denom[:,None,None]
            new=f+e[:,None]*d/(x*d).sum(1,keepdim=True)
            # The control retains two extra sensory lags, never the plastic update.
            aux=t.where(self.active,new,last[:,:32])
            activity=t.where(self.active,v,f)
            recent=t.cat((x,y[:,None],e[:,None]),1)
        return (z,recent,aux,activity,P),(p-y).square().mean()

@t.no_grad()
def probe(model,state,x,truth):
    preds=t.stack([model(v,state)[1] for v in x.unbind(1)],1)
    return (preds*truth>0),preds.tolist()

def run(seed,plastic):
    t.manual_seed(seed)
    model=Model(plastic)
    assert sum(p.numel() for p in model.parameters())==7121
    opt=t.optim.Adam(model.parameters())
    t.manual_seed(seed+1000000)
    x=normalize(t.randn(N,4,32),dim=-1)
    law=(t.randint(2,(N,4)).float()*2-1)*((t.rand(N,4).argsort(1)+1)*.25)
    state=tuple(t.zeros(N,k) for k in (16,34,32,32))+(t.eye(32).repeat(N,1,1),)
    assert sum(z.numel()*z.element_size() for z in state)==4552*N
    checks=[];losses=[];saved=[];norms=[]
    def pack(z):
        saved.append(z.element_size()*z.numel())
        return z
    for start in range(0,1536,8):
        opt.zero_grad(set_to_none=True)
        saved.clear()
        with t.autograd.graph.saved_tensors_hooks(pack,lambda z:z):
            loss=0
            for step in range(start,start+8):
                if step<512:
                    law[:,:3]*=1-2*(t.rand(N,3)<1/64).float()
                idx=t.randint(3 if step<512 else 4,(N,))
                if step==512:idx.fill_(3)
                state,l=model.ingest(x[I,idx],law[I,idx],state)
                loss=loss+l/8
            loss.backward()
        opt.step()
        state=tuple(z.detach() for z in state)
        losses.append([loss.item(),sum(saved)])
        norms.append(float(state[0].norm(dim=1).max()))
        if start+8 in [768,1024,1280,1536]:
            hit,pred=probe(model,state,x,law)
            checks.append(dict(at=start+8,abc=hit[:,:3].float().mean().item(),D=hit[:,3].float().mean().item(),pred=pred))
    idx=t.randperm(N)%4
    changed=law.clone();changed[I,idx]*=-1
    with t.no_grad():
        new,_=model.ingest(x[I,idx],changed[I,idx],state)
        hit,pred=probe(model,new,x,changed)
    rev=hit[I,idx].float().mean().item()
    keep=hit[t.arange(4)[None,:]!=idx[:,None]].float().mean().item()
    metrics=[rev,keep,min(r['abc'] for r in checks),min(r['D'] for r in checks)]
    return dict(metrics=metrics,score=sum(metrics)/4,passed=all(a>=b for a,b in zip(metrics,[.9,.95,.95,.9])),
                checkpoints=checks,loss_saved=losses,peak=max(norms),law=law.tolist(),changed=idx.tolist(),final=pred)

def pair(seed):
    a=run(seed,True);b=run(seed,False)
    assert a['law']==b['law'] and a['changed']==b['changed']
    assert [v[1] for v in a['loss_saved']]==[v[1] for v in b['loss_saved']]
    return dict(seed=seed,plastic=a,gru=b,gap=a['score']-b['score'])

def stage(pool,name,seeds):
    rows=[]
    for v in pool.map(pair,seeds):
        rows.append(v)
        print(v['seed'],v['plastic']['metrics'],v['gru']['metrics'],flush=True)
    wins=sum(r['gap']>0 for r in rows);n=sum(r['gap']!=0 for r in rows)
    p=min(1.,2*sum(math.comb(n,j) for j in range(min(wins,n-wins)+1))/2**n)
    out=dict(torch=t.__version__,seconds=time.monotonic()-start,wins=wins,p=p,
             gap=sum(r['gap'] for r in rows)/len(rows),
             passes=sum(r['plastic']['passed'] for r in rows),
             saved=rows[0]['plastic']['loss_saved'][0][1],
             means={arm:[sum(r[arm]['metrics'][i] for r in rows)/len(rows) for i in range(4)] for arm in ['plastic','gru']})
    print(name,out,flush=True)
    (ROOT/('final_'+name+'.json')).write_text(json.dumps(dict(**out,rows=rows),allow_nan=False))
    return out

if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(6) as pool:
        if stage(pool,'screen',range(111001,111007))['passes']>=5:
            r=stage(pool,'heldout',range(112001,112013))
            print('PASS',r['passes']>=10 and r['gap']>=.10 and r['wins']>=10 and r['p']<.05)
