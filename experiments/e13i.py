from .e13 import Contrast,t,sys,run
from .e12f import Spread


class UnitSpread(Spread):
    def forward(self,z):
        p=z[...,-8:-4:2]
        mix=self.gain(t.cat((z,z.square()),-1))[...,1:]
        return t.cat((p-p.mean(-1,keepdim=True),mix.expand_as(p)),-1)


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Contrast()
    net.mod=UnitSpread()
    net.load_state_dict(t.load(f'runs/e13f_{seed}.pt',weights_only=True))
    run(seed,net,'i',audit=True)
