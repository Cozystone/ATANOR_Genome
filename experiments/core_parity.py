"""Audit gradients and optimizer boundaries without modifying the candidates."""
import json
import copy
import torch as t
from .core_causal import Online
from .core_trajectory import build
from .core_life import ROOT,draw,stream,world,finish


def audit(kind,seed,long):
    m=build(kind,seed)
    m.load_state_dict(t.load(f'runs/trajectory_{kind}_{seed}_{long}.pt',weights_only=True))
    live=Online(m,long)
    ref=copy.deepcopy(m)
    opt=t.optim.Adam(ref.parameters())
    x,u=draw(stream(60000+seed),512)
    u=u[:,:1]
    maxima=dict(pred=0,fast=0,grad=0,weight=0,adam_first=0)
    def record(k,a,b):
        maxima[k]=max(maxima[k],float((a.detach()-b.detach()).abs().max()))
    for i in range(0,512,8):
        a,b=x[i:i+8],u[i:i+8]
        obs=[]
        for j in range(8):
            p,_=live.predict(a[j:j+1],b[j:j+1])
            y=world(a[j:j+1],b[j:j+1],('A','B','R','A')[i//128])
            s=finish(y,b[j:j+1])
            live.observe(0,y,s)
            obs.append((p,y,s))
        predictions,target,store=[t.cat(v,0).reshape(1,8,-1) for v in zip(*obs)]
        pred,f=ref.sequence(a[None],b.T,target,ref.fast,long)
        loss=(pred-target).square().mean()+t.nn.functional.binary_cross_entropy_with_logits(
            ref.base.logits(target),(store.squeeze(-1)-.2)/.6)
        opt.zero_grad()
        loss.backward()
        if i==0:
            expected=[w.detach()-opt.defaults['lr']*w.grad/(w.grad.abs()+opt.defaults['eps'])
                      for w in ref.parameters()]
        opt.step()
        ref.fast.copy_(f)
        if i==0:
            for w,r in zip(ref.parameters(),expected):
                record('adam_first',w,r)
        record('pred',pred,predictions)
        record('fast',f,live.f)
        for w,r in zip(m.parameters(),ref.parameters()):
            record('weight',w,r)
            record('grad',w.grad,r.grad)
    return maxima


if __name__=='__main__':
    t.set_num_threads(1)
    rows={str((k,i,b)):audit(k,i,b) for k in ('atcu','gru','mlp') for i in range(1,7) for b in (True,False)}
    (ROOT/'parity.json').write_text(json.dumps(rows,indent=2))
    for k in ('atcu','gru','mlp'):
        print(k,{field:max(r[field] for j,r in rows.items() if k in j) for field in next(iter(rows.values()))})
