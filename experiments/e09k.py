from .e09j import run
from atcu.forecast import Temporal
from .conflict import Conflict


class Noisy(Temporal):
    world=Conflict
    floor=.79


if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    run(seed,Noisy,"e09k_conflict")
    run(seed,Temporal,"e09k")
