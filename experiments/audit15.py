"""Observer only. Fresh random-action rollouts from earlier materials."""
from .grow12 import Materials,t,input_row


class Audit:
    def __init__(self,seed,b):
        self.seed = seed
        self.paint,self.laws = b.w.paint,b.w.laws
        self.stats = t.zeros(3,3,dtype=t.double)

    def score(self,b,branches,pred,step):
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
        losses = []
        for base,weights in branches:
            p,_ = base(x,None)
            q,_ = b.ctx(x,p,a,y,None)
            z = b.layer.encode(x,skin,p,q)
            for wt in weights:
                r = b.layer.predict((None,wt),z,q)
                err = r[...,0].gather(2,a[...,None]).squeeze(-1)-y
                losses.append(err.double().square().mean())
        delta = t.stack(losses[1:])-losses[0]
        self.stats += t.stack((t.ones_like(pred),delta.square(),(pred-delta).square()),1)
