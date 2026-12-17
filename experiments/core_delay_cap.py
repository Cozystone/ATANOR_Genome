import torch as t,numpy as np,time,json
from torch import nn
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.width=40
  self.w=nn.Linear(3,40); self.v=nn.Linear(3,1)
  self.read=nn.Linear(40,1)
 def forward(self,h,x):
  w=self.w(x)
  z=h+((self.v(x).tanh()-(h*w).sum(-1,True))/(1+w.square().sum(-1,True)))*w
  return z/(z.norm(dim=-1,keepdim=True)/3).clamp_min(1)
def run(seed):
 t.set_num_threads(1)
 rng=np.random.default_rng(seed)
 signs=rng.choice([-1,1],(2,2048))
 data={(s,c):t.tensor([ [s,c,0]]+[[0,0,0]]*8+[[0,0,1]],dtype=t.float32).unbind() for s in [-1,1] for c in [-1,1]}
 result={}
 for label in ('cap','protected'):
  t.manual_seed(seed)
  model=Net();opt=t.optim.Adam(model.parameters())
  assert sum(p.numel() for p in model.parameters())==205
  h=t.zeros(model.width);row={};peak=0.;lat=[]
  axis=np.zeros(40);w=model.read.weight.detach().numpy()[0]
  for phase,c in enumerate([1,-1]):
   blocks=[]
   for s in signs[phase]:
    states=[]
    for j,x in enumerate(data[s,c]):
     st=time.perf_counter_ns()
     h=model(h,x)
     if j==9:
      pred=model.read(h)[0];loss=(pred-int(s*c)).square()
      opt.zero_grad(set_to_none=True);loss.backward()
      if label=='protected':old=w.copy()
      opt.step();h=h.detach()
      if label=='protected':
       w-=axis*((w-old)@axis/max(axis@axis,1e-12))
       axis+=int(s*c)*h.numpy()
     lat.append((time.perf_counter_ns()-st)*1e-6)
     states.append(h.detach())
    peak=max(peak,t.stack(states).norm(dim=1).max().item())
    blocks.append([float(pred.item()*s*c>0),loss.item()])
   row['AB'[phase]+'_blocks']=np.array(blocks).reshape(-1,128,2).mean(1).tolist()
   with t.no_grad():
    z=h.repeat(256,1)
    gen=np.random.default_rng(seed+700000)
    for _ in range(4):
     x=t.Tensor(np.column_stack([gen.choice([-1,1],256),gen.choice([-1,1],256),np.zeros(256)]))
     z=model(z,x)
     for _ in range(8):z=model(z,t.zeros_like(x))
     z=model(z,t.Tensor([[0,0,1]]).expand(256,3))
    for tag,c0 in [('A',1),('B',-1)]:
     vals=[]
     for sign in (-1,1):
      zz=z
      for x in data[sign,c0]:zz=model(zz,x.expand(256,3))
      vals.append(model.read(zz).flatten().numpy()*c0)
     v=np.stack(vals,1)
     row[tag+str(phase)]=dict(acc=float(((v*[-1,1])>0).mean()),mse=float(((v-[-1,1])**2).mean()),paired=float((v[:,1]>v[:,0]).mean()),scores=v.tolist())
  row.update(maxh=peak,p95=float(np.percentile(lat,95)),update95=float(np.percentile(lat[9::10],95)),memory=(row['A1']['paired']+row['B1']['paired'])/2)
  row['passed']=bool(peak<=3.00001 and row['memory']>=.85 and min(row['A0']['acc'],row['A1']['acc'],row['B1']['acc'])>=.9 and row['A0']['acc']-row['A1']['acc']<=.05)
  result[label]=row
 return result
if __name__=='__main__':
 seeds=list(range(328101001,328101007))
 with ProcessPoolExecutor(6) as pool:rows=dict(zip(seeds,pool.map(run,seeds)))
 out=dict(base='6219695',seeds=seeds,params=205,delay=8,trials_per_phase=2048,torch=t.__version__,rows=rows)
 Path('results/core_v1/delay_cap_projection.json').write_text(json.dumps(out,allow_nan=False))
 base=json.load(open('results/core_v1/integrated_delay.json'))['rows']
 for label in ['cap','protected','ATCU','GRU']:
  a=np.array([[r['memory'],*[r[k]['acc'] for k in ['A0','A1','B1']],r['maxh'],r['p95'],r['update95'],r['passed']] for r in [v[label] for v in (rows if label in ('cap','protected') else base).values()]])
  print(label,a[:,:4].round(3) if label in ('cap','protected') else '',a.mean(0),a.max(0),flush=True)
