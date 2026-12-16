from pathlib import Path
from statistics import mean
import json
import sys


def report(root,tag,start=11001):
    rows=[json.loads((root/f'e11{tag}_{i}.json').read_text()) for i in range(start,start+6)]
    print(tag,sum(all(r['gates'].values()) for r in rows), 'old',sum(r['gates']['old'] for r in rows))
    for mode in ('live','fixed' if tag=='a' else 'reset','steady'):
        values=[r[mode] for r in rows]
        print(mode, *(round(mean(v[k] for v in values),4) for k in ('reverse','returned','hit','skip','whole','need')))
        if mode=='live':
            blocks=[b for v in values for b in v['blocks'][1:]]
            print('first five need meals', [round(mean(int(b[j]) for b in blocks if len(b)>j),3) for j in range(5)])
            print('failed',[[k for k,v in r['gates'].items() if not v] for r in rows])


if __name__=='__main__':
    for tag in sys.argv[2:]:
        root=Path(sys.argv[1])
        start=11101 if tag=='replication' else 11001
        report(root,'f' if start==11101 else tag,start)
        if tag in ('f','replication'):
            rows=[json.loads((root/f'e11probe_{i}.json').read_text()) for i in range(start,start+6)]
            for key,fields in [('paired',['paired','delayed']),('shifted',['reverse','returned'])]:
                print(key,[(k,round(mean(r[key][k] for r in rows),4)) for k in fields])
