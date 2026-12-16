import json
from pathlib import Path
from .long_stream import long_stream,t
from .e06 import run,gates
from atcu.dual import Dual


def stress(name, cls, start):
    t.set_num_threads(1)
    rows=[]
    for s in range(start,start+6):
        stop=True
        for noise in (.01,.03):
            a=run(s,noise,"dense",cls,long_stream)
            b=run(s,noise,"develop",cls,long_stream)
            rows.extend([a,b])
            flags=gates(b,a)
            print(s,noise,flags,[v["rank"] for v in b["reads"][3::4]],
                  max(max(v["mse"]) for v in b["reads"]),flush=True)
            stop &= not flags[2]
        if stop:
            break
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{name}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":
    stress("e06i",Dual,66801)
