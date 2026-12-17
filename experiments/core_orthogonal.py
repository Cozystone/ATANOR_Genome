"""Single trial. Rest consolidates fast-corrected outputs by an isometry."""
import copy,math,json,time,torch as t
from experiments.core_compare import model
from experiments.core_life import ROOT,draw,stream,test,check,world,finish,ProcessPoolExecutor
from atcu.core_v1 import OutputPlastic

class Active(OutputPlastic):
    """Online two-dimensional full orthogonal fit."""
    def basis(self):
        with t.enable_grad():
            point=t.zeros(self.core.read.out_features,requires_grad=True)
            axis=t.autograd.grad(self.core.logits(point),point)[0]
        return t.nn.functional.normalize(axis,dim=0)

    def fit(self,cross,first):
        # Maximize tr(Q^T C) over both components of O(2).
        a,b,c,d=cross.flatten(-2).unbind(-1)
        if first:
            # Rank one: tie broken by preserving the learned axis complement.
            determinant=(self.axis@cross@self.axis)
        else:
            determinant=a*d-b*c
        sign=t.where(determinant<0,-1.,1.)
        x=a+sign*d
        y=b-sign*c
        angle=t.atan2(y,x)
        co,si=angle.cos(),angle.sin()
        return t.stack([co,si,-sign*si,sign*co],-1).reshape(*cross.shape)

    def change(self,x,u,y,s,fixed=False):
        if fixed:
            return super().change(x,u,y,s,True)
        _,z=self.signal(x,u)
        head=self.core.read
        affine=t.cat([head.weight.T,head.bias[None]],0)
        return affine@(self.fit(z.transpose(-1,-2)@y,True)-t.eye(2))


class Rest:
    def __init__(self,m,on):
        self.m=m
        self.on=on
        self.a=t.eye(2)
        self.stat=t.zeros(2,2)
        self.cross=t.zeros(2,2)
        self.n=0

    def tick(self,x,u,y):
        _,z=self.m.signal(x,u)
        pred=z@self.a
        self.stat.add_(t.outer(z.flatten(),y.flatten()))
        self.a.copy_(self.m.fit(self.stat,self.n==0))
        self.n+=1
        if self.n==8:
            self.n=0
            self.stat.zero_()
        if not self.on:
            return pred
        self.cross.add_(t.outer(z.flatten(),(z@self.a).flatten()))
        if self.n==0:
            left,_,right=t.linalg.svd(self.cross)
            q=left@right
            head=self.m.core.read
            head.weight.copy_(q.T@head.weight)
            head.bias.copy_(head.bias@q)
            self.a.copy_(t.eye(2))
            self.cross.zero_()
            self.n=0
        return pred

    def view(self):
        if self.on:
            assert not self.n and t.equal(self.a,t.eye(2)) and not self.cross.any()
            return self.m
        # Isolated evaluation copy folds the live fast coefficient into the readout.
        import copy
        m=copy.deepcopy(self.m)
        head=m.core.read
        q=self.a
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
            restored=Rest(copy.deepcopy(b.m),on)
            restored.m.load_state_dict(b.m.state_dict())
            if not on:
                restored.a.copy_(b.a)
            b=restored
            err=max(err,max((s-w).abs().max().item() for s,w in zip(m.parameters(),b.m.parameters())))
    return dict(err=err,p95=sorted(times)[486],sec=sum(times)/1000)

def senses(g,n):
    x,u=draw(g,n)
    a,b=x.split(1,-1)
    r=.8*a+.6*b
    d=(-.6*a+.8*b)/8
    return t.cat([.8*r-.6*d,.6*r+.8*d],1),u


def law(x,u,deg):
    a=math.radians(deg)
    c,s=math.cos(a),math.sin(a)
    return world(x,u,'A')@t.tensor([[c,s],[-s,c]])


def evaluate(m,i):
    from experiments.core_gate import rate
    g=stream(71000+i)
    x,u=senses(g,1024)
    y=law(x,u[:,:1],0)
    q,v=senses(g,1024)
    d=m.change(x,u[:,:1],y,finish(y,u[:,:1]))
    return rate(m.score(m.forecast(q,v,d)),finish(law(q,v,0),v))


def multi(k,i,on):
    from experiments.core_gate import rate
    m=make(k,i)
    r=Rest(m,on)
    b=Rest(copy.deepcopy(m),on)
    x,u=senses(stream(60000+i),512)
    q,v=senses(stream(70000+i),1024)
    stats=[];err=0;times=[];keep=[];mses=[]
    for j in range(512):
        angle=(0,60,120,0)[j//128]
        a,w=x[j:j+1],u[j:j+1,:1]
        y=law(a,w,angle)
        start=time.perf_counter_ns()
        p=r.tick(a,w,y)
        m.score(p)
        times.append((time.perf_counter_ns()-start)/1e6)
        p2=b.tick(a,w,y)
        err=max(err,(p-p2).abs().max().item())
        if (j+1)%8==0:
            fresh=Rest(copy.deepcopy(b.m),on)
            if not on:fresh.a.copy_(b.a)
            b=fresh
            err=max(err,max((s-w).abs().max().item() for s,w in zip(m.parameters(),b.m.parameters())))
        if (j+1)%128==0:
            view=r.view()
            true=law(q,v,angle)
            truth=finish(true,v)
            assert (truth[:,0]!=truth[:,1]).all()
            stats.append(rate(view.core.values(q,v),truth))
            mses.append(float((view.signal(q,v)[1]-true).square().mean()))
            if angle:keep.append(evaluate(view,i))
    return [min(keep),min(stats[1:3]),stats[-1],err,sorted(times)[486],sum(mses[1:3])/2,min(stats+keep)>=.95 and err==0]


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
    out['multi']=multi(k,i,on)
    return out

if __name__=='__main__':
    jobs=[(k,i,on) for i in range(1,7) for k in ['atcu','gru','mlp'] for on in (False,True)]
    with ProcessPoolExecutor(6) as pool:
        d=dict(zip(map(str,jobs),pool.map(worker,jobs)))
    (ROOT/'orthogonal_trial.json').write_text(json.dumps(d,indent=2))
    for k in ['atcu','gru','mlp']:
      for mode in ('False','True'):
        a=[v for j,v in d.items() if k in j and mode in j]
        print(k,mode,[i+1 for i,v in enumerate(a) if v['joint']],[round(sum(v[j] for v in a)/6,6) for j in ('keep','new','back')],[max(v['boundary'][j] for v in a) for j in ('err','p95','sec')])
        rows=[v['multi'] for v in a]
        print([i+1 for i,r in enumerate(rows) if r[-1]],[round(sum(r[j] for r in rows)/6,6) for j in (0,1,2,5)],max(r[3] for r in rows),max(r[4] for r in rows))
