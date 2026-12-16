from .e06l import evaluate,long_stream,stream,varied
from atcu.direct import Direct,Propagated

if __name__=="__main__":
    evaluate("e06n",Propagated,67301,[long_stream,stream,varied],Direct)
