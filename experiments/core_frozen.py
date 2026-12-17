"""Diagnostic only. Freeze both sensory and action encoder."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch as t
from .core_life import ROOT, run


def freeze(seed):
    t.set_num_threads(1)
    ref=json.loads((ROOT/'gate3.json').read_text())[str((seed,False))]['ref']
    return run(seed,False,'ARA',ref,frozen=True)


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(freeze,range(1,7)))
    (ROOT/'frozen.json').write_text(json.dumps(rows,indent=2))
