import json
from pathlib import Path
from statistics import mean
import sys


def report(root,tag,start):
    pairs=[json.loads((Path(root)/f'e13{tag}_{i}.json').read_text()) for i in range(start,start+6)]
    rows=sum(pairs,[])
    flags=[(all(r['transfer'] for r in p),all(r['stress']['passed'] for r in p)) for p in pairs]
    print(tag,flags,'joint',sum(all(pair) for pair in flags))
    for name in ('growth','kept','blank','opposite','kept0','kept1'):
        vals=[r[name] if name in r else r['stress'][name] for r in rows]
        print(name,*(round(mean(v[k] for v in vals),4) for k in ('meal','whole')))
    for i,r in enumerate(rows):
        if not r['stress']['passed']:
            print(i,[(round(r['stress'][k]['meal'],3),round(r['stress'][k]['whole'],4)) for k in ('kept0','kept1')])


if __name__=='__main__':
    report(sys.argv[1],sys.argv[2],int(sys.argv[3]))
