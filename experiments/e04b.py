"""E04-B. Shared orthogonal sensor coordinates, and dual synapses."""
import json
from pathlib import Path
import torch as t
from torch import nn
from .e04 import Motion, ATCU, carry, features, motion, step, fast, score


class Tied(nn.Module):
    def __init__(self, trainable=True):
        super().__init__()
        self.frame = nn.Parameter(t.zeros(8,8),requires_grad=trainable)
        self.cell = ATCU(4,8)
        self.double()

    def basis(self):
        return t.matrix_exp(self.frame-self.frame.T)

    def forward(self, x, actions):
        h = x @ self.basis()
        for a in actions:
            h = self.cell(h,a)
        return h

    def decoder(self,h):
        return h @ self.basis().T


def evaluate(net, cues, rule, state, first, start_basis):
    h = features(net,cues)
    y = cues[2]
    transform = start_basis.T @ net.basis().detach()
    data = {}
    for name, syn in (("raw",state),("carry",carry(state,transform))):
        before = score(syn,h,y)[:2]
        for i in (2,3):
            syn = rule.observe(syn,h[:,i],y[:,i])
        after = score(syn,h,y)
        target = y.clone()
        target[:,0].neg_()
        syn = rule.observe(syn,h[:,0],target[:,0])
        data[name] = [before,after,score(syn,h,target)]
    data["drift"] = float((h[:,:2]-first[:,:2]).norm()/first[:,:2].norm())
    data["residual"] = float((h[:,:2]-first[:,:2]@transform).norm()/first[:,:2].norm())
    return data


def run(seed, moving, rebase=False, test_seed=64300, environment=Motion):
    t.manual_seed(seed)
    net = Tied(moving)
    opt = t.optim.Adam(net.parameters())
    env = environment(seed)
    rule = fast(seed-2000)
    cues = env.cues(test_seed+seed)
    tests = [env.batch(test_seed+10+i,i,5,2048) for i in (0,1)]
    def update(k,group):
        x = env.batch(seed*10000+k,group,k%5+1)
        prev = net.basis().detach()
        step(net,opt,x)
        if rebase:
            with t.no_grad():
                transform = prev.T @ net.basis()
                for bank in net.cell.parameters():
                    if rebase == "local":
                        # The current action stream is the only activity signal.
                        used = t.bincount(x[1].flatten(), minlength=len(bank)) > 0
                        bank.copy_(t.where(used[:, None], bank, bank@transform))
                    else:
                        bank.copy_(bank@transform)
    for k in range(1000):
        update(k,0)
    first = features(net,cues)
    state = rule.blank(first[:,0])
    for i in (0,1):
        state = rule.observe(state,first[:,i],cues[2][:,i])
    basis = net.basis().detach()
    row = dict(seed=seed,moving=moving,rebase=rebase,initial=score(state,first,cues[2])[:2],
               before=[motion(net,v) for v in tests],during=[])
    for k in range(1000,2000):
        update(k,1)
        if (k+1)%250==0:
            row["during"].append(evaluate(net,cues,rule,state,first,basis))
    row["after"] = [motion(net,v) for v in tests]
    return row


def experiment(tag, moving, rebase=False, test_seed=64300, environment=Motion):
    t.set_num_threads(1)
    rows = []
    for seed in (64101,64102,64103):
        r=run(seed,moving,rebase,test_seed,environment)
        end=r["during"][-1]
        print(seed,r["before"],r["after"],end["drift"],end["residual"],
              [max(v[0] for phase in end[arm] for v in phase) for arm in ("raw","carry")],flush=True)
        rows.append(r)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    mode=sys.argv[1]
    assert mode in ("moving","static")
    experiment("e04b_"+mode,mode=="moving")
