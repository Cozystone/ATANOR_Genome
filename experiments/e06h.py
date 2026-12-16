from .e06 import experiment, stream
from .noisy import varied
from atcu.dual import Dual

if __name__=="__main__":
    experiment("e06h",Dual,stream,66701)
    experiment("e06h_varied",Dual,varied,66701)
