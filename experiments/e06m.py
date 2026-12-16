from .e06l import evaluate,Calibrated,long_stream,stream,varied
from atcu.direct import Direct

if __name__=="__main__":
    evaluate("e06m",Direct,67201,[long_stream,stream,varied],Calibrated)
