"""Counterfactual update branches see identical observations, never test labels."""
from copy import deepcopy
from .e14 import model, Expanded, t, sys, run
from .e13 import updater, Path, json
from atcu.impact import Impact, Slope
from .audit15 import Audit


class Proposals(Expanded):
    def change(self,state,z,p,a,y):
        shadow = super().change(state[0],z,p,a,y)
        return shadow,state[1]

    def blank(self):
        shadow = super().blank()
        return shadow,shadow[1]


def matched(counts,seed):
    n,f,s,j = counts
    g = t.Generator().manual_seed(seed)
    due = t.arange(14,sum(counts),15)
    slots = due[t.randperm(len(due),generator=g)[:s+j]]
    schedule = t.full((sum(counts),),-1)
    schedule[slots[:s]] = 2
    schedule[slots[s:]] = 3
    rest = (schedule<0).nonzero().flatten()
    schedule[rest[t.randperm(len(rest),generator=g)]] = t.tensor([0]*n+[1]*f)
    return schedule.tolist()


class Compare:
    def __init__(self,seed,b,arm):
        self.b = b
        self.u = updater(seed,b,'composite')
        self.arm = arm
        self.impact = Slope() if arm=='c' else Impact()
        self.audit = Audit(seed,b)
        self.pending = None
        self.buf = []
        self.counts = [0]*4

    @property
    def step(self):
        return self.u.step

    def condition(self,k,skin,state):
        if not self.buf:
            self.h = getattr(self,"last_h",None)
        self.k,self.skin = k.transpose(0,1),skin
        self.u.condition(k,skin,state)

    def errors(self,branches):
        x,a,y,skin,k = [t.stack(v,1) for v in zip(*self.buf)]
        out = []
        for base,weights in branches:
            p,_ = base(x,self.h)
            q = self.b.ctx.predict(x,p,k)
            z = self.b.layer.encode(x,skin,p,q)
            for w in weights:
                r = self.b.layer.predict((None,w),z,q)
                out.append(r[...,0].gather(2,a[...,None]).flatten()-y.flatten())
        return t.stack(out)

    def __call__(self,x,a,y):
        self.buf.append((x,a,y,self.skin[:,0],self.k[:,0]))
        if len(self.buf)<9:
            self.u(x,a,y)
            return
        if self.pending is not None:
            branches,record = self.pending
            self.impact.observe(record,self.errors(branches))
        due = (self.u.count+1)*9 >= 128
        old = deepcopy(self.b.base) if due else self.b.base
        self.u(x,a,y)
        shadow,w = self.b.state
        weights = (w,shadow[1])
        branches = [(old,weights)]
        if due:
            branches.append((deepcopy(self.b.base),weights))
        ids = t.arange(1,2*len(branches))
        features,pred = self.impact.forecast(self.errors(branches),ids)
        self.pending = branches,(ids,features,pred)
        choice = len(ids) if self.arm=='a' else int(t.cat((pred.new_zeros(1),pred)).argmin())
        if self.arm=='r':
            choice = self.schedule[sum(self.counts)]
        if due and self.arm=='c' and self.step-4000 > 1536//135:
            self.audit.score(self.b,branches,pred,self.step)
        if due and choice<2:
            self.b.base.load_state_dict(old.state_dict())
        self.b.state = shadow,weights[choice%2]
        self.counts[choice] += 1
        self.last_h = self.b.h
        self.buf.clear()


def evaluate(seed,arm):
    t.set_num_threads(1)
    net = model(seed,'a')
    net.__class__ = Proposals
    trials = []

    def make(seed,b,mode):
        trials.append(Compare(seed,b,arm))
        if arm=='r':
            i = len(trials)-1
            counts = json.loads(Path(f'runs/e15b_{seed}.json').read_text())[i]['choices']
            trials[-1].schedule = matched(counts,seed+5700000+i*100)
        return trials[-1]

    rows = run(seed,net,None,make_update=make)
    for r,u in zip(rows,trials,strict=True):
        if arm=='c':
            r['audit'] = u.audit.stats.tolist()
        r['choices'] = u.counts
        r['risk'] = u.impact.stats.tolist()
        r['behavior'] = r['transfer'] and r['stress']['passed'] and r['stress']['preserved']
    Path(f'runs/e15{arm}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    for arm in sys.argv[2:]:
        evaluate(int(sys.argv[1]),arm)
