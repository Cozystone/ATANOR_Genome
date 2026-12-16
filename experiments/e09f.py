from .e09e import run
from atcu.forecast import Modulated

if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),Modulated,"e09f")
