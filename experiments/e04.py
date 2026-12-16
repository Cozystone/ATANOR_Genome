"""Integrate the ATCU endpoint with the previously fitted E03-E synapses."""
import json
from pathlib import Path
import torch as t
from torch import nn
from atcu import ATCU
from atcu.transport import carry, align
from .drift_world import Motion
from .e03e import Damped


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8,8,bias=False)
        self.cell = ATCU(4,8)
        self.decoder = nn.Linear(8,8,bias=False)
        self.double()

    def forward(self, x, actions):
        h = self.encoder(x)
        for a in actions:
            h = self.cell(h, a)
        return h


def fast(seed):
    root = Path(__file__).resolve().parents[1]/"results/e03"
    p = next(r["power"] for r in json.loads((root/"direction.json").read_text()) if r["seed"]==seed)
    scale = json.loads((root/f"e03e_{seed}.json").read_text())[-1]["ridge"]
    m = Damped(p)
    m.root.requires_grad_(False).fill_(scale**.5)
    return m


def step(m, opt, data):
    x, a, z = data
    before = m(x,a)
    loss = (m.decoder(before)-z).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return before.detach()


@t.no_grad()
def features(m, cues):
    x,a,_,_ = cues
    return m(x.reshape(-1,8), a.reshape(1,-1)).view_as(x)


@t.no_grad()
def score(state, h, y):
    pred = (state[0][:,None]*h).sum(-1)
    return [[float((p-v).square().mean()),float((p*v>0).double().mean())]
            for p,v in zip(pred.T,y.T)]


@t.no_grad()
def motion(m, data):
    x,a,z = data
    pred = m.decoder(m(x,a))
    return [float((pred-z).square().mean()),float((t.cosine_similarity(z,pred)>3**.5/2).double().mean())]


def run(seed, test_seed=64200):
    t.manual_seed(seed)
    m = Body()
    env = Motion(seed)
    opt = t.optim.Adam(m.parameters())
    rule = fast(seed-2000)
    cues = env.cues(test_seed+seed)
    y = cues[2]
    tests = [env.batch(test_seed+10+i, i, 5, 2048) for i in (0,1)]
    for j in range(1000):
        step(m,opt,env.batch(seed*10000+j,0,j%5+1))
    first = features(m,cues)
    state = rule.blank(first[:,0])
    for i in (0,1):
        state = rule.observe(state,first[:,i],y[:,i])
    row = dict(seed=seed, initial=score(state,first,y)[:2], motor_before=[motion(m,v) for v in tests])
    transform = t.eye(8,dtype=t.double)
    row["during"] = []
    for j in range(1000):
        data = env.batch(seed*10000+1000+j,1,j%5+1)
        old = step(m,opt,data)
        with t.no_grad():
            transform = transform @ align(old, m(*data[:2]))
        if j in (249,499,749,999):
            h = features(m,cues)
            row["during"].append(dict(step=j+1, old=score(state,h,y)[:2],
                carried=score(carry(state,transform),h,y)[:2],
                drift=float((h[:,:2]-first[:,:2]).norm()/first[:,:2].norm())))
    row["motor_after"] = [motion(m,v) for v in tests]
    row["arms"] = {}
    for name, syn, z in (("frozen",state,first), ("raw",state,h), ("carry",carry(state,transform),h)):
        for i in (2,3):
            syn = rule.observe(syn,z[:,i],y[:,i])
        before = score(syn,z,y)
        target = y.clone()
        target[:,0].neg_()
        syn = rule.observe(syn,z[:,0],target[:,0])
        row["arms"][name] = [before,score(syn,z,target)]
    return row


if __name__ == "__main__":
    t.set_num_threads(1)
    rows = []
    for seed in (64101,64102,64103):
        row = run(seed)
        print(seed,row["motor_before"],row["motor_after"],row["during"][-1],flush=True)
        print({k:round(max(m[0] for phase in v for m in phase),4) for k,v in row["arms"].items()},flush=True)
        rows.append(row)
    Path("runs").mkdir(exist_ok=True)
    Path("runs/e04.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
