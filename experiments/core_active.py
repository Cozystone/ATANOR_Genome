"""Single trial. Rest consolidates fast-corrected outputs by an isometry."""
import json,time,torch as t
from experiments.core_compare import model
from experiments.core_life import ROOT,draw,stream,test,check,world,finish,ProcessPoolExecutor
from atcu.core_v1 import OutputPlastic

class Active(OutputPlastic):
    """Fit an isometry on the learned store-sensitive output subspace."""
    def basis(self):
        with t.enable_grad():
            point=t.zeros(self.core.read.out_features,requires_grad=True)
            axis=t.autograd.grad(self.core.logits(point),point)[0]
        return t.nn.functional.normalize(axis,dim=0)

    def fit(self,z,y):
        # O(1) least squares, identity at a tie.
        proj=z@self.axis
        target=y@self.axis
        return t.where((proj-target).square() <= (proj+target).square(),0.,-2.)

    def change(self,x,u,y,s,fixed=False):
        if fixed:
            return super().change(x,u,y,s,True)
        _,z=self.signal(x,u)
        head=self.core.read
        affine=t.cat([head.weight.T,head.bias[None]],0)
        return self.fit(z,y).unsqueeze(-1)*(affine@t.outer(self.axis,self.axis))


class Rest:
    def __init__(self,m,on):
        self.m=m
        self.on=on
        self.a=t.zeros(())
        self.cross=t.zeros(2,2)
        self.n=0

    def tick(self,x,u,y):
        _,z=self.m.signal(x,u)
        v=(z@self.m.axis).unsqueeze(-1)*self.m.axis
        pred=z+self.a*v
        self.a.copy_(self.m.fit(z,y).squeeze())
        if not self.on:
            return pred
        self.cross.add_(t.outer(z.flatten(),(z+self.a*v).flatten()))
        self.n+=1
        if self.n==8:
            left,_,right=t.linalg.svd(self.cross)
            q=left@right
            head=self.m.core.read
            head.weight.copy_(q.T@head.weight)
            head.bias.copy_(head.bias@q)
            self.a.zero_()
            self.cross.zero_()
            self.n=0
        return pred

    def view(self):
        if self.on:
            assert not self.n and not self.a and not self.cross.any()
            return self.m
        # Isolated evaluation copy folds the live fast coefficient into the readout.
        import copy
        m=copy.deepcopy(self.m)
        head=m.core.read
        q=t.eye(2)+self.a*t.outer(m.axis,m.axis)
        head.weight.copy_(q.T@head.weight)
        head.bias.copy_(head.bias@q)
        return m

def make(k,i):
    m=Active(model(k))
    m.load_state_dict(t.load(f'runs/output_{k}_{i}.pt',weights_only=True))
    m.axis=m.basis()
    return m

def path(k,i,p,ref,on):
    m=make(k,i)
    r=Rest(m,on)
    g,h=stream(60000+i),stream(70000+i)
    initial=test(m,h)
    old={}
    ok=min(ref.values())>=.8
    suffix='1' if 'R' in p else ''
    reports=[]
    for name in p:
        n=2048 if name=='M' else 1024
        x,u=draw(g,n)
        u=u[:,:1]
        y=t.where(t.rand(n,1,1,generator=g)<.5,world(x,u,'A'),world(x,u,'B')) if name=='M' else world(x,u,name)
        for j in range(n):
            r.tick(x[j:j+1],u[j:j+1],y[j:j+1])
            if (j+1)%(n//4)==0:

                row=test(r.view(),h)
                reports.append(row)
                for a,v in old.items():
                    ok=ok and row[a+suffix]>=v-.05
                if name=='M':
                    ok=ok and all(row[a]>=ref[a]-.05 for a in 'AB')
        for a in ('AB' if name=='M' else name):
            ok=ok and row[a+suffix]>=ref[a]*.95
            old[a]=row[a+suffix]
    retained,_=check(r.view(),h)
    return dict(ok=ok and retained,rows=reports,initial=initial)

def boundary(k,i,on):
    m=make(k,i)
    r=Rest(m,on)
    b=Rest(make(k,i),on)
    x,u=draw(stream(60000+i),512)
    u=u[:,:1]
    times=[]
    err=0
    for j in range(512):
        a,v=x[j:j+1],u[j:j+1]
        y=world(a,v,('A','B','R','A')[j//128])
        start=time.perf_counter_ns()
        pred=r.tick(a,v,y)
        m.score(pred)
        times.append((time.perf_counter_ns()-start)/1e6)
        pred2=b.tick(a,v,y)
        err=max(err,(pred-pred2).abs().max().item())
        if (j+1)%8==0:
            restored=Rest(make(k,i),on)
            restored.m.load_state_dict(b.m.state_dict())
            if not on:
                restored.a.copy_(b.a)
            b=restored
            err=max(err,max((s-w).abs().max().item() for s,w in zip(m.parameters(),b.m.parameters())))
    return dict(err=err,p95=sorted(times)[486],sec=sum(times)/1000)

@t.no_grad()
def worker(job):
    t.set_num_threads(1)
    k,i,on=job
    ref=json.load(open(ROOT/'life.json'))[str((k,i))]['ref']
    out={p:path(k,i,p,ref,on) for p in ['AB','BA','M','ARA']}
    out['boundary']=boundary(k,i,on)
    out['ok']=all(out[p]['ok'] for p in ['AB','BA','M','ARA'])
    out['keep']=out['AB']['rows'][-1]['A']
    out['old']=out['AB']['rows'][3]['A']
    out['prior']=out['ARA']['rows'][3]['R']
    out['new']=out['ARA']['rows'][7]['R']
    out['back']=out['ARA']['rows'][11]['A']
    out['joint']=out['ok'] and out['keep']>=out['old']-.05 and min(out['keep'],out['new'],out['back'])>=.95 and out['new']>out['prior'] and out['boundary']['err']==0
    return out

if __name__=='__main__':
    jobs=[(k,i,on) for i in range(1,7) for k in ['atcu','gru','mlp'] for on in (False,True)]
    with ProcessPoolExecutor(6) as pool:
        d=dict(zip(map(str,jobs),pool.map(worker,jobs)))
    (ROOT/'active_trial.json').write_text(json.dumps(d,indent=2))
    for k in ['atcu','gru','mlp']:
      for mode in ('False','True'):
        a=[v for j,v in d.items() if k in j and mode in j]
        print(k,mode,[[i+1 for i,v in enumerate(a) if v[j]] for j in ('ok','joint')],[round(sum(v[j] for v in a)/6,6) for j in ('old','keep','prior','new','back')],[max(v['boundary'][j] for v in a) for j in ('err','p95','sec')])
