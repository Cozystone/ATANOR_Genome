from .e09 import walk,train,EventAgent,MotorBasis,ceiling,metrics,passed,deepcopy,Path,t,json


class Convex(MotorBasis):
    @t.no_grad()
    def observe(self,before,action,after):
        super().observe(before,action,after)
        w=self.coeff[action]
        v=w.sort(descending=True).values
        tau=(v.cumsum(0)-1)/t.arange(1,len(v)+1)
        w.copy_((w-tau[v>tau][-1]).clamp_min(0))


def run(seed,cls,tag):
    m,_=train(seed,EventAgent)
    r=dict(seed=seed,oracle=ceiling(seed,True),random=ceiling(seed,False),
           online=walk(deepcopy(m),seed,True,cls),frozen=walk(m,seed,False))
    print(seed,passed(r),metrics(r),flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{tag}_{seed}.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),Convex,"e09b")
