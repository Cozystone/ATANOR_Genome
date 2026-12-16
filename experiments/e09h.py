from .e09e import run
from atcu.forecast import Deep
from .conflict import Conflict


class Noisy(Deep):
    world=Conflict
    floor=.79


if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    run(seed,Deep,"e09h")
    run(seed,Noisy,"e09h_conflict")
