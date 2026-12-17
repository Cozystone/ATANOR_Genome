from pathlib import Path
from statistics import mean
import json


def report(root,arm):
    def load(name):
        return json.loads((root/(name+'.json')).read_text())
    rows = [load(f'{arm}_{s}') for s in range(17001,17007)]
    pairs = [r['paired'] for r in rows]
    print(arm,'paired',sum(p['paired']>.8 and p['issued']<min(p[k] for k in ('copy','swap','zero'))
                            for p in pairs),mean(p['issued'] for p in pairs))
    for h in ('1','9'):
        ok = []
        for i in range(2):
            cases = [r[h][i] for r in rows]
            visual = [c['issued']<min(c['copy'],c['velocity']) for c in cases]
            full = [v and c['issued']<min(c['zero'],c['stale']) and
                    (h=='9' or c['issued']<load(f'../body/body_{s}')[i]['gru']['mse'])
                    for s,(v,c) in enumerate(zip(visual,cases),17001)]
            ok.append(full)
            print(h,i,*(round(mean(c[k] for c in cases),8) for k in
                        ('issued','zero','stale','copy','velocity')),sum(visual),sum(full))
        print('joint',sum(map(all,zip(*ok))))


if __name__=='__main__':
    for variant in ('time','signed','static'):
        report(Path('results/weave'),variant)
