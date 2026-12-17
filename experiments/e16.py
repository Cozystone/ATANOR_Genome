from .e14 import model, Expanded, run, sys, t
from .e13 import updater, json, Path
from .audit16 import Probe
from atcu.response import Response, General
from copy import deepcopy


class Population(Response):
    def __init__(self):
        super().__init__()
        samples = [r['response'] for s in range(11101,11107)
                   for r in json.loads(Path(f'runs/e16b_{s}.json').read_text())]
        self.w = t.tensor(samples,dtype=t.double).mean(0)

    def fit(self,x,y):
        pass


class Adaptive(Expanded):
    def decode(self,z,q,r):
        actual = super().decode(z,q,r)
        if self.arm=='d' and t.is_grad_enabled() and z.requires_grad:
            p = z[...,-8:-4].unflatten(-1,(2,2))
            return self.response.surrogate(p,q,r,actual)
        return actual

    def blank(self):
        state = super().blank()
        return (state,super().blank()),state[1]

    def change(self,state,z,p,a,y):
        (main,(inv,w)),current = state
        updated = super().change(main,z,p,a,y)
        q = z[...,-4:].unflatten(-1,(2,2))
        key = self.key(z)
        r = key@current.float()
        before = self.decode(z,q,r)[...,0]
        sensitivity = self.response.sensitivity(p,q,r)
        if self.arm=='r':
            sensitivity = sensitivity.flip(-1)
        x = key.flatten().double()*sensitivity.flatten()[a.item()]
        residual = y.item()-before.flatten()[a.item()].item()
        d = inv@x
        gain = d/(1+x@d)
        if self.arm!='a':
            inv = inv-t.outer(gain,d)
            w = w+gain[:,None]*residual
        result = updated[1]+w
        s = key@result.float()
        after = self.decode(z,q,s)[...,0]
        self.response.fit(self.response.design((p,q,r),(p,q,s)),after-before)
        return (updated,(inv,w)),result


class Life:
    def __init__(self,seed,b):
        self.b = b
        self.u = updater(seed,b,'composite')
        self.probe = Probe(seed,b)
        self.response = b.layer.response = General() if b.layer.arm in ('d','f') else Response()
        if b.layer.arm=='k':
            self.response = b.layer.response = Population()
        self.start = b.state[1]
        self.buf = []
        self.last = None

    @property
    def step(self):
        return self.u.step

    def condition(self,k,skin,state):
        if not self.buf and (self.u.count+1)*9>=128 and (isinstance(self.response,General) or self.b.layer.arm=='l'):
            self.frozen = deepcopy(self.response)
        self.u.condition(k,skin,state)
        self.k,self.skin = k.transpose(0,1),skin

    def __call__(self,x,a,y):
        self.buf.append((x,self.skin[:,0],self.k[:,0]))
        due = len(self.buf)==9 and (self.u.count+1)*9>=128
        if due:
            old = deepcopy(self.b.base)
        self.u(x,a,y)
        if len(self.buf)!=9:
            return
        if due:
            end = self.b.state[1]
            if self.step-4000>1536//135:
                self.probe.measure(self.b,old,self.start,end,getattr(self,"frozen",self.response),self.step)
            xs,skin,k = [t.stack(seq,1) for seq in zip(*self.buf)]
            layer = self.b.layer
            states = []
            for base in (old,self.b.base):
                p,_ = base(xs,self.last)
                q = self.b.ctx.predict(xs,p,k)
                z = layer.encode(xs,skin,p,q)
                r = layer.key(z)@end.float()
                states.append(((p,q,r),layer.decode(z,q,r)[...,0]))
            self.response.fit(self.response.design(states[0][0],states[1][0]),states[1][1]-states[0][1])
        self.start = self.b.state[1]
        self.last = self.b.h
        self.buf.clear()


def evaluate(seed,arm):
    t.set_num_threads(1)
    net = model(seed,'a')
    net.__class__ = Adaptive
    net.arm = arm
    lives = []

    def make(seed,b,mode):
        lives.append(Life(seed,b))
        return lives[-1]

    rows = run(seed,net,None,make_update=make)
    for row,u in zip(rows,lives,strict=True):
        row.update(response=u.response.w.tolist(),energy=u.probe.stats.tolist(),
                   old_mse=u.probe.loss,behavior=row['transfer'] and row['stress']['passed']
                   and row['stress']['preserved'])
    Path(f'runs/e16{arm}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')


if __name__=='__main__':
    for arm in sys.argv[2:]:
        evaluate(int(sys.argv[1]),arm)
