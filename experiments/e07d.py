from .e07b import experiment
from atcu.predictor import Anchored,Modulated

if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    experiment("e07d",seed,Modulated)
    experiment("e07d_base",seed,Anchored)
