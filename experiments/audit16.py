"""Independent directional measurement. Never sends observations to the learner."""
from .audit15 import Audit, Materials, t, input_row
from atcu.response import features


class Probe(Audit):
    def __init__(self,seed,b):
        super().__init__(seed,b)
        self.loss = []

    def measure(self,b,old,start,end,response,step):
        w = Materials(self.seed,128,5200000+step)
        w.paint = self.paint.expand(128,-1,-1)
        w.laws = self.laws.expand(128,-1)
        a = t.zeros(128,dtype=t.long)
        buf = []
        for j in range(9):
            if j%3==0:
                w.arrive()
            x,skin = input_row(w.sense(j%3),a),w.skin()
            a = w.bits()
            buf.append((x,skin,a,w.act(j%3,a)))
        x,skin,a,y = [t.stack(seq,1) for seq in zip(*buf)]
        states = []
        for base in (old,b.base):
            p,_ = base(x,None)
            q,_ = b.ctx(x,p,a,y,None)
            z = b.layer.encode(x,skin,p,q)
            key = b.layer.key(z)
            for wt in (start,end):
                r = key@wt.float()
                states.append(((p,q,r),z))
        first,z = states[0]
        base = b.layer.decode(z,first[1],first[2])[...,0]
        for i,(state,z) in enumerate(states[1:]):
            pred = response.design(first,state)@response.w
            actual = b.layer.decode(z,state[1],state[2])[...,0]
            change = (actual-base).double()
            for j,err in enumerate((change,change-pred,change-pred.flip(-1))):
                self.stats[i,j] += err.square().sum()
        error = actual.gather(2,a[...,None]).squeeze(-1)-y
        self.loss.append(error.double().square().mean().item())
