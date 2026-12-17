"""Post hoc controls only. Frozen groups never promoted to a candidate."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch as t
from .core_compare import model
from .core_life import ROOT,run
from atcu.core_v1 import OutputPlastic


def control(job):
    kind,seed,mode=job
    t.set_num_threads(1)
    ref=json.loads((ROOT/'life.json').read_text())[str((kind,seed))]['ref']
    out={}
    for path in ('AB','BA','M','ARA'):
        m=OutputPlastic(model(kind))
        m.load_state_dict(t.load(f'runs/output_{kind}_{seed}.pt',weights_only=True))
        r=run(seed,False,path,ref,frozen=mode=='head',model=m,
              slow=mode!='off',freeze_head=mode=='features')
        out[path]=[r['ok'],r.get('stream',False)]
    print(job,sum(x[0] for x in out.values()),flush=True)
    return out


if __name__=='__main__':
    jobs=[(kind,seed,mode) for seed in range(1,7) for kind in ('atcu','gru','mlp')
          for mode in ('off','features','head')]
    with ProcessPoolExecutor(6) as pool:
        rows=dict(zip(map(str,jobs),pool.map(control,jobs)))
    (ROOT/'factorial.json').write_text(json.dumps(rows,indent=2))
