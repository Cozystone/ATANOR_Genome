from .e06l import evaluate,long_stream,stream,varied
from atcu.direct import Direct,Mixture

if __name__=="__main__":
    evaluate("e06o",Mixture,67401,[long_stream,stream,varied],Direct)
