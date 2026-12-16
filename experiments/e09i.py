from .e09e import run
from atcu.forecast import Contrast
from .conflict import Conflict


class Noisy(Contrast):
    world=Conflict
    floor=.79


if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    run(seed,Contrast,"e09i")
    run(seed,Noisy,"e09i_conflict")
