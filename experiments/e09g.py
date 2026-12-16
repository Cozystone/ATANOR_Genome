from .e09e import run
from atcu.forecast import Modulated


class Endpoint(Modulated):
    endpoint=True


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),Endpoint,"e09g")
