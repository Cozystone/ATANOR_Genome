"""Recompute E13 gates from saved measurements, independently of runners."""
from pathlib import Path
import json
import math
import sys
from statistics import mean


def read(path):
    pair=json.loads(path.read_text())
    assert len(pair)==2
    for r in pair:
        v=r['kept']
        assert v['n']==r['blank']['n']==r['opposite']['n']>0
        for name in ('kept','opposite','blank'):
            stat=r[name]
            assert sum(a for a,b in stat['items'])==stat['n']
            assert abs(sum(b for a,b in stat['items'])/stat['n']-stat['meal'])<1e-6
            assert all(math.isfinite(stat[k]) for k in ('meal','whole','hit','skip'))
        assert r['transfer']==(v['meal']>=.80 and v['whole']>=.79 and v['hit']>=.80
            and v['skip']<=.20 and v['meal']-max(r[k]['meal'] for k in ('blank','opposite'))>=.20)
        if 'stress' in r:
            s=r['stress']
            assert s['passed']==all(s[k]['meal']>=.8 and s[k]['whole']>=.79 for k in ('kept0','kept1'))
            if 'preserved' in s:
                assert s['preserved']==(all(s['old'].values()) and s['steady']['meal']>=.85 and s['switch']['meal']>=.80)
    return pair


def audit(root):
    files=sorted(root.glob('e13*.json'))
    groups={}
    for path in files:
        name,seed=path.stem.split('_')
        groups.setdefault((name,int(seed)//100),[]).append(read(path))
    for key,pairs in groups.items():
        assert len(pairs)==6,key
        rows=sum(pairs,[])
        transfer=sum(all(r['transfer'] for r in p) for p in pairs)
        gates=[transfer]
        rates=[mean(r['kept']['meal'] for r in rows)]
        if 'stress' in rows[0]:
            gates.append(sum(all(r['stress']['passed'] for r in p) for p in pairs))
            gates.append(sum(all(r['transfer'] and r['stress']['passed'] and
                             r['stress'].get('preserved',True) for r in p) for p in pairs))
            rates.extend(mean(r['stress'][k]['meal'] for r in rows) for k in ('kept0','kept1'))
        print(key,gates,[round(v,4) for v in rates])
    print(len(files),'pairs')


if __name__=='__main__':
    audit(Path(sys.argv[1] if len(sys.argv)>1 else 'results/e13'))
