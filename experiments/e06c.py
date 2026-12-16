from .e06 import experiment, stream
from atcu.pooled import Pooled

if __name__=="__main__":
    experiment("e06c",Pooled,stream,66201)
