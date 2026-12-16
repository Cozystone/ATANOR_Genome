from .e06i import stress
from .e06 import experiment,stream
from .noisy import varied
from atcu.temporal import Temporal

if __name__=="__main__":
    stress("e06j",Temporal,66901)
    experiment("e06j_base",Temporal,stream,66901)
    experiment("e06j_varied",Temporal,varied,66901)
