from .e06 import experiment, stream
from .noisy import varied
from atcu.forms import OrthogonalBirth

if __name__=="__main__":
    experiment("e06f",OrthogonalBirth,stream,66501)
    experiment("e06f_varied",OrthogonalBirth,varied,66501)
