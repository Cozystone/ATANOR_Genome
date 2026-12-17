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
   stats=[];times=[]
   for j in range(16):
    old=h
    o,c,p,b=[signs(n) for _ in range(4)]
    h=h.repeat(2,1);o,c,p,b=[u.repeat(2) for u in (o,c,p,b)]
    law=t.ones(2*n);law[n:]=-1
    s=t.full((2*n,2),.125);F=t.zeros(2*n,2,3)
    for obj in (o,-o):
     x=view(obj,c,p);z,d=predict(m,h,x,s,F)
     actual=effect(obj,law,s);F=write(F,x,actual-d)
     h=feedback(m,z,actual);s=s+actual
    need=t.stack((b>0,b<0),1).float()
    pre=.375-.125*need;post=pre+.75*need
    a,dp=choose(m,h,c,p,pre,F)
    y,dy=choose(m,h,c,p,post,F)
    moved,_=choose(m,h,-c,-p,post,F)
    rev,_=choose(m,h,c,p,post.flip(1),F)
    erase,_=choose(m,old.repeat(2,1),c,p,post,t.zeros_like(F))
    nofast,_=choose(m,h,c,p,post,t.zeros_like(F))
    ix=t.arange(n)+(t.arange(n)%2)*n
    unseen,_=choose(m,h[ix].repeat(2,1),c,p,post,F[ix].repeat(2,1,1))
    target=-law*b
    true=t.stack([effect(i*t.ones_like(law),law,post) for i in (1,-1)])
    plus=dp[0,:,0]*law>dp[0,:,1]*law
    minus=dp[1,:,0]*law<dp[1,:,1]*law
    stats.append(t.stack([y==target,(a==-target)&(y==target),moved==target,(rev==-target)&(y==target),erase==target,unseen==target,plus,a==-target,decision(true,post,p)==target,(dy-true).square().mean((0,2)),y!=a,y!=rev,minus,plus&minus,nofast==target],1))
    for i in range(64):
     args=(m,h[i:i+1],c[i:i+1],p[i:i+1],post[i:i+1],F[i:i+1])
     st=time.perf_counter_ns();choose(*args);times.append((time.perf_counter_ns()-st)*1e-6)
    h=t.where((signs(n)>0)[:,None],h[:n],h[n:])
   arr=t.cat(stats).numpy();v=arr.mean(0)
   passed=bool(min(v[6],v[12])>=.90 and (v[:4]>=[.85,.80,.80,.75]).all() and (abs(v[4:6]-.5)<=.05).all() and np.isfinite(peak))
   out[label]=dict(metrics=v.tolist(),passed=passed,weights=m.logits.softmax(0).tolist(),max_carried_h=peak,p95=float(np.percentile(times,95)),loss=np.mean(np.reshape(losslog,(-1,256)),1).tolist(),blocks=[x.mean(0).tolist() for x in np.split(arr,16)])
 return out
if __name__=='__main__':
 seeds=list(range(328102001,328102013))
 with ProcessPoolExecutor(6) as pool:rows=dict(zip(seeds,pool.map(run,seeds)))
 out=dict(base='98d8c74',seeds=seeds,params=208,fast=6,torch=t.__version__,columns='first joint_switch changed_view joint_invert erased unseen objectPlus_effect pre_choice oracle postMSE any_switch any_invert objectMinus_effect both_correct nofast',rows=rows)
 Path('results/core_v1/devaluation_delta.json').write_text(json.dumps(out,allow_nan=False))
 for label in ['ATCU','GRU']:
  r=[v[label] for v in rows.values()]
  print(label,np.mean([v['metrics'] for v in r],0),sum(v['passed'] for v in r),max(v['p95'] for v in r),max(v['max_carried_h'] for v in r),np.mean([v['weights'] for v in r],0))
