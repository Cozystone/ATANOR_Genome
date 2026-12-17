"""E14 deployment. Inactive links keep shadow statistics but carry zero current."""
from torch import nn
from .grow14 import Expanded,Quadratic,t,sys,Development
from .continuous13 import run


class Rotated(nn.Module):
    def __init__(self,key,rotation):
        super().__init__()
        self.original=key
        self.width=key.width
        self.register_buffer('rotation',rotation.detach())

    def forward(self,z):
        return self.original(z)@self.rotation


class Developing(Expanded):
    def blank(self):
        inv,w=super().blank()
        return (inv,w),w

    def change(self,state,z,p,a,y):
        (inv,w)=super().change(state[0],z,p,a,y)
        gain=self.dev(w.float(),(1-inv.diagonal()).float().clamp_min(0))
        self.trace.append((gain>0).flatten())
        return (inv,w),gain*w

    def transitions(self):
        out=[]
        for segment in t.stack(self.trace).split(4608):
            seen=t.zeros_like(segment[0])
            prev=seen
            totals=[]
            for epoch in segment.split(1536):
                past=t.cat((prev[None],epoch[:-1]))
                ever=t.cat((seen[None],epoch)).cummax(0).values
                on=epoch&~past
                totals.append(dict(active=int(epoch[-1].sum()),born=int((on&~ever[:-1]).sum()),
                                   cut=int((~epoch&past).sum()),returning=int((on&ever[:-1]).sum())))
                seen=ever[-1]
                prev=epoch[-1]
            out.append(totals)
        return out


def model(seed,tag):
    net=Expanded() if tag=='a' else Developing()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    key=Quadratic(net.key)
    dev=Development(key.width,seed)
    if tag!='a':
        dev.load_state_dict(t.load(f'runs/e14{tag}_{seed}.pt',weights_only=True))
        net.dev=dev
        net.trace=[]
    net.key=Rotated(key,dev.basis())
    return net.requires_grad_(False)


if __name__=='__main__':
    from pathlib import Path
    import json
    seed=int(sys.argv[1])
    tag=sys.argv[2]
    net=model(seed,tag)
    def snapshot(b,sets,opp):
        t.save(dict(base=b.base.state_dict(),state=b.state,sets=sets),
               f'runs/e14{tag}_{seed}_{int(opp)}.pt')

    t.set_num_threads(1)
    rows=run(seed,net,None,observer=snapshot)
    if tag!='a':
        for row,history in zip(rows,net.transitions(),strict=True):
            row['connections']=history
    Path(f'runs/e14{tag}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
