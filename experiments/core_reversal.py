import torch as t,numpy as np,time,json
from torch import nn
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
class Net(nn.Module):
 def __init__(self,a):
  super().__init__();self.a=a;self.width=40 if a else 6
  if a:self.w=nn.Linear(3,40);self.v=nn.Linear(3,1)
  else:self.cell=nn.GRUCell(3,6)
  self.read=nn.Linear(self.width,1)
  self.logits=nn.Parameter(t.zeros(3))
 def forward(self,h,x):
  if not self.a:return self.cell(x,h)
  w=self.w(x);z=h+((self.v(x).tanh()-(h*w).sum(-1,True))/(1+w.square().sum(-1,True)))*w
  return z/(z.norm(dim=-1,keepdim=True)/3).clamp_min(1)
def signs(n):return t.randint(2,(n,)).float()*2-1
def view(o,color,pos):return t.stack((o,o*color,o*pos),1)
def effect(o,law,s):
 z=o*law
 return t.minimum(t.stack((z>0,z<0),1).float()*.5,1-s)
def predict(m,h,x,s,F):
 z=m(h,x)
 a=t.ones_like(s);a[:,1]=-1
 q=t.stack((t.zeros_like(s),a,s),2).reshape(-1,3)
 v=m(z.repeat_interleave(2,0),q)
 return z,m.read(v).reshape(-1,2)+(F*(x*m.logits.softmax(0))[:,None,:]).sum(2)
@t.no_grad()
def write(F,x,error):
 return F+error[:,:,None]*x[:,None,:]
def feedback(m,z,d):return m(z,t.cat((t.zeros_like(d[:,:1]),d),1))
def choose(m,h,color,pos,s,F):
 o=t.ones_like(pos)
 x=t.cat([view(o,color,pos),view(-o,color,pos)])
 _,d=predict(m,h.repeat(2,1),x,s.repeat(2,1),F.repeat(2,1,1))
 return decision(d.view(2,-1,2),s,pos),d.view(2,-1,2)
def decision(d,s,pos):
 score=-(1-(s+d.clamp_min(0)).clamp_max(1)).square().sum(2)
 return t.where(score[0]==score[1],-pos,(score[0]>score[1]).float()*2-1)
def run(seed):
 t.set_num_threads(1);out={}
 for label in ['ATCU','GRU']:
  t.manual_seed(seed);m=Net(label=='ATCU')
  assert sum(p.numel() for p in m.parameters())==208
  opt=t.optim.Adam(m.parameters());t.manual_seed(seed+10000)
  n=32;h=t.zeros(n,m.width);peak=0.;losslog=[]
  for j in range(4096):
   law,o,c,p=[signs(n) for _ in range(4)]
   s=t.rand(n,2)*.25;loss=0;F=t.zeros(n,2,3)
   for k,obj in enumerate((o,-o,signs(n))):
    if k==2:s=t.rand(n,2);c,p=signs(n),signs(n)
    x=view(obj,c,p);z,d=predict(m,h,x,s,F)
    actual=effect(obj,law,s)
    loss=loss+(actual-d).square().mean()
    F=write(F,x,actual-d)
    h=feedback(m,z,actual);s=s+actual
    peak=max(peak,float(h.detach().norm(dim=1).max()),float(z.detach().norm(dim=1).max()))
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();h=h.detach()
   losslog.append(loss.item()/3)
  with t.no_grad():
   t.manual_seed(seed+20000)
   blocks=[];times=[]
   for j in range(16):
    o,c,p,b=[signs(n) for _ in range(4)]
    h=h.repeat(2,1);o,c,p,b=[u.repeat(2) for u in (o,c,p,b)]
    law=t.ones(2*n);law[n:]=-1
    F=t.zeros(2*n,2,3);s=t.full((2*n,2),.125)
    def touch(H,W,obj,L,body):
     nonlocal peak
     x=view(obj,c,p);z,d=predict(m,H,x,body,W)
     actual=effect(obj,L,body)
     H=feedback(m,z,actual)
     peak=max(peak,float(H.norm(dim=1).max()),float(z.norm(dim=1).max()))
     return H,write(W,x,actual-d),actual,(d-actual).square().mean(1)
    for obj in (o,-o):
     h,F,d,_=touch(h,F,obj,law,s);s=s+d
    need=t.stack((b>0,b<0),1).float()
    pre=.375-.125*need;post=pre+.75*need;target=law*b
    def probe(H,W,L):
     act,d=choose(m,H,c,p,pre,W)
     true=t.stack([effect(obj,L,pre) for obj in (t.ones_like(L),-t.ones_like(L))])
     return act,(true-d).square().mean((0,2))
    init,m0=probe(h,F,law)
    # Replenishment is followed by matched external depletion at each decision.
    old=F
    h,F,_,surprise=touch(h,F,init,-law,pre)
    corrected,m1=probe(h,F,-law)
    off,_=probe(h,old,-law)

    # latency fork only, never used by the return arm
    H,W,act=h,F,corrected
    first=t.where(act==-target,1,5)
    for k in range(2,5):
     H,W,_,_=touch(H,W,act,-law,pre)
     act,_=probe(H,W,-law)
     first=t.where((first==5)&(act==-target),k,first)
    old=F
    h,F,_,surprise2=touch(h,F,corrected,law,pre)
    back,m2=probe(h,F,law)
    offback,_=probe(h,old,law)
    sat,_=choose(m,h,c,p,post,F)
    for i in range(64):
     args=(m,h[i:i+1],c[i:i+1],p[i:i+1],post[i:i+1],F[i:i+1])
     st=time.perf_counter_ns();choose(*args);times.append((time.perf_counter_ns()-st)*1e-6)
    blocks.append(t.stack([init==target,corrected==-target,back==target,(back==target)&(sat==-target),off==init,off==-target,offback==corrected,m0,m1,m2,surprise,surprise2,first,(init==target)&(corrected==-target)&(back==target)&(sat==-target),sat==-target,corrected!=init],1).numpy())
    h=t.where((signs(n)>0)[:,None],h[:n],h[n:])
   arr=np.vstack(blocks);v=arr.mean(0)
   passed=bool((v[:4]>=[.90,.85,.85,.8]).all() and v[4]>.5 and v[5]<v[1] and np.isfinite(peak))
   out[label]=dict(metrics=v.tolist(),passed=passed,peak=peak,p95=float(np.percentile(times,95)),contacts=np.bincount(arr[:,12].astype(int),minlength=6)[1:].tolist(),blocks=[x.mean(0).tolist() for x in blocks])
 return out
if __name__=='__main__':
 seeds=list(range(328102001,328102013))
 with ProcessPoolExecutor(6) as pool:rows=dict(zip(seeds,pool.map(run,seeds)))
 out=dict(base='a4d7647',seeds=seeds,params=208,fast=6,torch=t.__version__,columns='initial corrected return joint_sat off_stick off_correct off_return_stick initial_mse corrected_mse return_mse surprise_mse return_surprise_mse latency_5_censored all_four sat switched',rows=rows)
 Path('results/core_v1/reversal_delta.json').write_text(json.dumps(out,allow_nan=False))
 for label in ['ATCU','GRU']:
  r=[v[label] for v in rows.values()]
  print(label,np.mean([v['metrics'] for v in r],0),sum(v['passed'] for v in r),max(v['p95'] for v in r),max(v['peak'] for v in r),np.sum([v['contacts'] for v in r],0))
