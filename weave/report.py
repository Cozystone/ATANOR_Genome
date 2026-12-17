from pathlib import Path
from statistics import mean
import json


def report(root):
    def load(name):
        return json.loads((root/(name+'.json')).read_text())
    pairs = load('paired')
    ridge = pairs.pop('ridge')
    def averages(rows):
        return {k:round(mean(r[k] for r in rows),8) for k in rows[0]}
    print('MuJoCo',averages(list(pairs.values())),ridge)
    for h in ('1','9'):
        for i in range(2):
            rows = [load(f'transfer_{seed}')[h][i] for seed in range(17001,17007)]
            controls = [load(f'../body/body_{s}')[i]['gru']['mse'] if h=='1' else float('inf')
                        for s in range(17001,17007)]
            wins = sum(r['issued']<min(v,r['zero'],r['copy'],r['velocity'],r['stale'])
                       for r,v in zip(rows,controls))
            print(h,i,averages(rows),'wins',wins)


if __name__=='__main__':
    report(Path('results/weave'))
