import json
from pathlib import Path
from statistics import mean
import sys


def summary(folder,tag,start):
    pairs=[json.loads((Path(folder)/f'e12{tag}_{i}.json').read_text()) for i in range(start,start+6)]
    rows=sum(pairs,[])
    print(tag,start,'joint',sum(all(all(r['gates'].values()) for r in pair) for pair in pairs))
    print({k:sum(r['gates'][k] for r in rows) for k in rows[0]['gates']})
    for name in ('growth','delay','kept','blank','other','steady','switch'):
        print(name,[round(mean(r[name][k] for r in rows),4) for k in ('meal','late','whole','hit','skip')])
    if tag=='f' and start==11101:
        files=[Path(folder)/f'e12uniform_{i}.json' for i in range(start,start+6)]
        if all(f.exists() for f in files):
            controls=sum([json.loads(f.read_text()) for f in files],[])
            print('uniform',mean(r['kept']['meal'] for r in controls))
            print('better',sum(a['kept']['meal']>b['kept']['meal'] for a,b in zip(rows,controls)))
        files=[Path(folder)/f'e12stress_{i}.json' for i in range(start,start+6)]
        if all(f.exists() for f in files):
            stress=[json.loads(f.read_text()) for f in files]
            print('stress',sum(all(r['passed'] for r in pair) for pair in stress))
            for key in ('prior0','kept0','blank0','prior1','kept1','blank1'):
                print(key,round(mean(r[key]['meal'] for pair in stress for r in pair),4))
    for i,pair in enumerate(pairs):
        print(start+i,[[k for k,v in r['gates'].items() if not v] for r in pair])


if __name__=='__main__':
    summary(sys.argv[1],sys.argv[2],int(sys.argv[3]))
