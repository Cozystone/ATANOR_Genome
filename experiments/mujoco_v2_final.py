import torch as t, gymnasium as gym, numpy as np, mujoco, time, json
from torch import nn
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
seeds=range(328100601,328100607)
N=2048
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        h=16
        self.sense=nn.Sequential(nn.Linear(4,h),nn.Tanh())
        self.motor=nn.Linear(1,h)
        self.read=nn.Linear(h,4)
        self.inject=nn.Linear(1,1)
    def forward(self,x,u):
        h=self.sense(x).expand(len(u),-1)
        w=self.motor(u)
        z=h+((self.inject(u).tanh()-(h*w).sum(1,True))/(1+(w*w).sum(1,True)))*w
        return self.read(z),z

def step(e,u,g):
    y,r,end,trunc,_=e.step(np.array([u],dtype=np.float32))
    new=e.reset(seed=int(g.integers(2**31)))[0] if end or trunc else y
    return y,new,int(end),int(trunc),int(r)

def run(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    g,rng,refg,refreset=[np.random.default_rng(seed+i*1000) for i in range(4)]
    e,ref=[gym.make('InvertedPendulum-v5') for _ in range(2)]
    x=e.reset(seed=seed)[0]
    q=ref.reset(seed=seed+90000)[0]
    model=Model()
    opt=t.optim.Adam(model.parameters())
    rows=dict(parameters=sum(p.numel() for p in model.parameters()))
    gravity=e.unwrapped.model.opt.gravity.copy()
    for name,mul in [('warm',1.),('normal',1.),('shift',1.5),('back',1.)]:
        for env in (e,ref):env.unwrapped.model.opt.gravity[:]=gravity*mul
        records=[]
        for j in range(N):
            v=refg.uniform(-3,3)
            with t.no_grad():
                estimate=model(t.Tensor(q),t.Tensor([[v]]))[0][0].numpy()
            actual,q,_,_,_=step(ref,v,refreset)
            probe=(estimate-actual)**2
            start=time.perf_counter_ns()
            obs=t.Tensor(x)
            if name=='warm':
                u=rng.uniform(-3,3)
            else:
                with t.no_grad():
                    grid=t.Tensor((np.arange(16)+rng.random(16))*6/16-3).view(-1,1)
                    preds,_=model(obs,grid)
                    u=grid[preds[:,1].abs().argmin(),0].item()
            prediction,h=model(obs,t.Tensor([[u]]))
            mid=time.perf_counter_ns()
            y,x,end,trunc,reward=step(e,u,g)
            now=time.perf_counter_ns()
            diff=(prediction[0]-t.Tensor(y)).square()
            loss=diff.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ms=(mid-start+time.perf_counter_ns()-now)/1e6
            records.append([loss.item(),np.mean(probe),reward,end,trunc,h.detach().norm().item(),ms,*probe,*diff.detach().tolist()])
        a=np.array(records)
        assert np.isfinite(a).all()
        rows[name]=dict(mse=a[:,0].mean(),common=a[:,1].mean(),reward=int(a[:,2].sum()),falls=int(a[:,3].sum()),trunc=int(a[:,4].sum()),maxh=a[:,5].max(),p95=np.percentile(a[:,6],95),common_dims=a[:,7:11].mean(0).tolist(),policy_dims=a[:,11:].mean(0).tolist(),blocks=[z.mean(0).tolist() for z in np.split(a,8)])
    e.close();ref.close()
    return rows

if __name__=='__main__':
    root=Path('results/core_v1')
    out=json.loads((root/'mujoco_min.json').read_text())
    assert out['versions']==[gym.__version__,mujoco.__version__,t.__version__]
    base=out.pop('rows')
    with ProcessPoolExecutor(6) as pool:
        rows=dict(zip(seeds,pool.map(run,seeds)))
    out.update(base='f379ffa',attempt=2,formula='h+((tanh(v*u+c)-h.w)/(1+w.w))*w, scalar affine initialized after read',rows={'ATCU-v2':rows})
    def mean(r):
        return np.mean([v[k]['common'] for v in r.values() for k in ['normal','shift','back']])
    def reward(k):
        return np.mean([v[k]['reward'] for v in rows.values()])
    a=[v[n] for v in rows.values() for n in ('normal','shift','back')]
    passed=bool(mean(rows)<mean(base['GRU-param']) and reward('shift')>=2020 and reward('back')>=2030 and max(v['maxh'] for v in a)<=4 and max(v['p95'] for v in a)<1)
    out['verdict']='pass' if passed else 'ATCU-v2 rejected after two failures; stopped'
    (root/'mujoco_v2_final.json').write_text(json.dumps(out,allow_nan=False,indent=2))
    print(out['verdict'],rows[seeds[0]]['parameters'],mean(rows),max(v['maxh'] for v in a),max(v['p95'] for v in a))
    for name in ['normal','shift','back']:
        print(name,np.mean([v[name]['common'] for v in rows.values()]),reward(name))
    print((1-mean(rows)/mean(base['GRU-param']))*100,(1-182/1060)*100)
