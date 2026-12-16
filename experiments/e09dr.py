from .e09c import Shared,run,t


class Bounded(Shared):
    @t.no_grad()
    def observe(self,before,action,after):
        super().observe(before,action,after)
        v=self.coeff.sort(descending=True).values
        tau=(v.cumsum(1)-1)/t.arange(1,len(v)+1)
        threshold=tau.gather(1,(v>tau).sum(1,keepdim=True)-1)
        self.coeff.copy_((self.coeff-threshold).clamp_min(0))


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),Bounded,"e09dr")
