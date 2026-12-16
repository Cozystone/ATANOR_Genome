from copy import deepcopy
from .e09e import t,train,read,gates,Path,json
from .e09h import Deep,Noisy


def run(seed,cls,tag):
    slow=None
    @t.no_grad()
    def average(net,step):
        nonlocal slow
        if slow is None:
            slow=deepcopy(net)
        else:
            t._foreach_lerp_(list(slow.parameters()),list(net.parameters()),step**-.5)
    fast=train(seed,cls,average)
    for m,suffix in ((fast,"_fast"),(slow,"")):
        r=dict(seed=seed,normal=read(m,seed),swap=read(m,seed,True),floor=getattr(m,"floor",.73))
        r["gates"]=gates(r)
        print(tag,seed,suffix,all(r["gates"].values()),[round(r["normal"][k]["view"],3)
             for k in ("hidden","known","opaque")],flush=True)
        Path("runs").mkdir(exist_ok=True)
        Path(f"runs/{tag}{suffix}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    run(seed,Deep,"e09j")
    run(seed,Noisy,"e09j_conflict")
