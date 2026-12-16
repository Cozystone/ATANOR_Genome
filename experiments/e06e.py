from .e06 import experiment, stream
from .noisy import varied
from atcu.forms import Tangent

if __name__=="__main__":
    experiment("e06e",Tangent,stream,66401)
    experiment("e06e_varied",Tangent,varied,66401)
