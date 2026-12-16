"""Check the reachability of all E06 gates from clean world information."""
import sys
from .noisy import stream,varied,t


def preflight(start):
    t.set_num_threads(1)
    for fn in (stream,varied):
        for noise in (.01,.03):
            low=1
            for seed in range(start,start+6):
                for _,_,p in fn(seed,noise):
                    if p:
                        q,y,x,_=p
                        correct=(q@x.T).argmax(-1)==t.arange(len(y))[:,None]
                        low=min(low,float(correct.double().mean(1).min()))
            print(fn.__name__,noise,low)


if __name__=="__main__":
    preflight(int(sys.argv[1]))
