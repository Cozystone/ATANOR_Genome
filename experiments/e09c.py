from .e09b import Convex,run,t


class Shared(Convex):
    @t.no_grad()
    def observe(self,before,action,after):
        super().observe(before,action,after)
        other=t.arange(len(self.coeff))!=action
        self.coeff[other]+=(1-self.coeff.sum(0))/(len(self.coeff)-1)


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),Shared,"e09c")
