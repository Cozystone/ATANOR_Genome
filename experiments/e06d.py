from .e06 import experiment, stream
from .noisy import varied
from atcu.forms import Forms

if __name__=="__main__":
    experiment("e06d",Forms,stream,66301)
    experiment("e06d_varied",Forms,varied,66301)
