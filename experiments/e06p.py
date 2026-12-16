from .e06l import evaluate,long_stream,stream,varied
from atcu.direct import Direct,Mixture

if __name__=="__main__":
    evaluate("e06p",Mixture,67501,[long_stream,stream,varied],Direct)
