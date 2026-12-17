import json
from pathlib import Path
from statistics import mean
import sys


def report(root,modes):
    data = {}
    for mode in modes:
        rows = [json.loads((root/f'keep_{mode}_{s}.json').read_text())
                for s in range(17001,17007)]
        data[mode] = rows
        print(mode,*[round(mean(r[i]['score'][j] for r in rows),8)
                     for i,j in ((0,0),(1,0),(0,1),(1,1))])
        if 'wipe' in rows[0][1]:
            print('wipe after B',*[round(mean(r[1]['wipe'][j] for r in rows),8)
                                     for j in range(2)])
    for mode in ('full','local'):
        if mode in data:
            print(mode,'passed',sum(r[1]['score'][0]<min(a[1]['score'][0],b[1]['score'][0])
                    and r[1]['score'][1]<r[0]['score'][1]
                    for r,a,b in zip(data[mode],data['plain'],data['diagonal'])))


    if 'scalar' in data:
        for prefix in ('','reverse_'):
            rows = list(zip(*(data[prefix+m] for m in ('full','plain','scalar'))))
            saved = [all(f[1]['score'][j]<min(a[1]['score'][j],b[1]['score'][j])
                         for j in (0,1)) for f,a,b in rows]
            print(prefix,'both final',sum(saved),'plus B learning',
                  sum(ok and f[1]['score'][1]<f[0]['score'][1] for ok,(f,_,_) in zip(saved,rows)))

if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2:])
