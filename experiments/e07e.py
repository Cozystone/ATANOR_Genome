from .e07b import experiment
from .conjunction import Conjunction
from atcu.predictor import Modulated

if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    experiment("e07e",seed,Modulated,Conjunction)
    experiment("e07e_base",seed,Modulated)
