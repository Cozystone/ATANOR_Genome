from atcu.folded import Folded
from .e13 import t,Contrast,run,sys


class FoldedContrast(Folded,Contrast):
    pass


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=FoldedContrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    run(seed,net,'g',audit=True)
