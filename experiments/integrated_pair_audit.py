"""Read-only instrumentation of the same deterministic screening trajectories."""
import integrated_pair as ip
import torch as t
import json
from concurrent.futures import ProcessPoolExecutor
original=ip.Net.update

def measure(row):
    entries=[]
    def audit(self,x,seq,state,y):
        after,loss=original(self,x,seq,state,y)
        if not t.is_grad_enabled() and not entries:
            pred,_,q,mem=self(x,seq,state)
            change=(after[1]*x).sum(1)-mem
            diff=q*change-q.square()*(y-pred)
            entries.append(dict(q=q.tolist(),initial=pred.tolist(),target=y.tolist(),
                                post_same_q=(pred+q*change).tolist(),max_identity_error=float(diff.abs().max())))
        return after,loss
    ip.Net.update=audit
    actual=ip.run(row['seed'],True)
    assert actual==row['integrated']
    return entries[0]

if __name__=='__main__':
    rows=json.loads((ip.ROOT/'screen.json').read_text())['rows']
    with ProcessPoolExecutor(6) as pool:out=list(pool.map(measure,rows))
    (ip.ROOT/'screen_audit.json').write_text(json.dumps(out))
    q=t.tensor([v['q'] for v in out])
    print(q.abs().mean(),q.square().mean(),q.square().max(),max(v['max_identity_error'] for v in out))
    for k in ['initial','post_same_q']:
        print(k,sum(a*b>0 for v in out for a,b in zip(v[k],v['target'])))
