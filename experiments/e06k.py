from .e06i import stress
from .e06 import experiment,stream
from .noisy import varied
from atcu.temporal import Separated

if __name__=="__main__":
    stress("e06k",Separated,67001)
    experiment("e06k_base",Separated,stream,67001)
    experiment("e06k_varied",Separated,varied,67001)
