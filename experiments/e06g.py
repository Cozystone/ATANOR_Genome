from .e06 import experiment, stream
from .noisy import varied
from atcu.forms import Reuse

if __name__=="__main__":
    experiment("e06g",Reuse,stream,66601)
    experiment("e06g_varied",Reuse,varied,66601)
