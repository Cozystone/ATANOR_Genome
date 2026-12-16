from copy import deepcopy
from .e09l import Noisy,follow,strict,train,Path,t,json


def run(seed,tag="e09m"):
    slow=None
    @t.no_grad()
    def average(net,step):
        nonlocal slow
        if slow is None:
            slow=deepcopy(net)
        else:
            t._foreach_lerp_(list(slow.parameters()),list(net.parameters()),step**-.5)
    fast,w,h,last=train(seed,Noisy,average,True)
    for net,suffix in ((slow,""),(fast,"_fast")):
        r={k:follow(net,w,h,last,k) for k in ("normal","swap","snack")}
        r.update(seed=seed,floor=.79)
        r["gates"]=strict(r)
        print(seed,suffix,all(r["gates"].values()),r["normal"]["paired"],flush=True)
        Path("runs").mkdir(exist_ok=True)
        Path(f"runs/{tag}{suffix}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
