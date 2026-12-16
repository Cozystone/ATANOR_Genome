from .e07b import experiment
from atcu.predictor import Anchored

if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    experiment("e07c",seed,Anchored)
    experiment("e07c_base",seed)
