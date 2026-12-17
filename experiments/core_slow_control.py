"""Post hoc paired removal of slow updates on the exact stream and checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import json
import torch as t
from .core_compare import model
from atcu.core_v1 import OutputPlastic
from .core_life import ROOT,run


def paired(job):
    seed,path=job
    t.set_num_threads(1)
    ref=json.loads((ROOT/'life.json').read_text())[str(('atcu',seed))]['ref']
    m=OutputPlastic(model('atcu'))
    m.load_state_dict(t.load(f'runs/output_atcu_{seed}.pt',weights_only=True))
    return run(seed,False,path,ref,model=m,slow=False)


if __name__=='__main__':
    jobs=[(i,k) for i in range(1,7) for k in ('AB','BA','M','ARA')]
    with ProcessPoolExecutor(6) as pool:
        rows=dict(zip(map(str,jobs),pool.map(paired,jobs)))
    (ROOT/'no_slow.json').write_text(json.dumps(rows,indent=2))
    for i in range(1,7):
        print(i,[int(r['ok']) for k,r in rows.items() if k.startswith(f'({i},')])
