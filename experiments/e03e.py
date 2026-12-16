"""Learn the scale of isotropic damping from prediction errors in new streams."""
from pathlib import Path
import json
import torch as t
from .e03c import assess
from .e02 import SEEDS
from .stream import world


class Damped(t.nn.Module):
    def __init__(self, power):
        super().__init__()
        self.power = power
        self.root = t.nn.Parameter(t.ones((), dtype=t.double))

    @staticmethod
    def blank(x):
        return t.zeros_like(x), x.new_zeros(len(x), x.size(-1), x.size(-1))

    def observe(self, state, x, y):
        w, c = state
        c = c+x[:,:,None]*x[:,None,:]
        mean = c / c.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
        lam, u = t.linalg.eigh(mean)
        scale = (lam.clamp_min(0)+self.root.square()+t.finfo(x.dtype).eps)**self.power
        g = (u @ (((x[:,None]@u).squeeze(1)*scale)[:,:,None])).squeeze(-1)
        g = g/(x*g).sum(1, keepdim=True)
        return w+g*(y-(w*x).sum(1))[:,None], c


def train(seed, power):
    m = Damped(power)
    opt = t.optim.Adam(m.parameters())
    idx = t.arange(128)
    for j in range(2000):
        key = seed*10000+3000+j
        g = t.Generator().manual_seed(key+5000)
        x, y = world(key, 128, 4, (.6, .8)[j%2])
        state = m.blank(x[:,0])
        order = t.rand(128,4,generator=g).argsort(1)
        losses = []
        for k in range(8):
            i = order[:,k] if k<4 else t.randint(4,(128,),generator=g)
            if k==6:
                y[idx,i] *= -1
            noisy = lambda a: t.nn.functional.normalize(a+.01*t.randn(a.shape,generator=g,dtype=t.double))
            state = m.observe(state, noisy(x[idx,i]), y[idx,i])
            nxt = t.randint(4,(128,),generator=g)
            losses.append(((noisy(x[idx,nxt])*state[0]).sum(1)-y[idx,nxt]).square().mean())
        opt.zero_grad()
        t.stack(losses).mean().backward()
        opt.step()
    return m


if __name__ == "__main__":
    import sys
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    power = next(r["power"] for r in json.loads((root/"direction.json").read_text()) if r["seed"]==seed)
    learned = train(seed,power)
    rows = []
    for m in (Damped(power), learned):
        for noise in (0.,.01,.03):
            history = assess(m, noise, 63601)
            passed = all(max(a,b)<=.10 and acc>=.95 for _,a,b,acc in history)
            print(seed,m.root.item()**2,noise,passed,history[-1],flush=True)
            rows.append(dict(ridge=m.root.item()**2,noise=noise,passed=passed,history=history))
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e03e_{seed}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")

