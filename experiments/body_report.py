import json
from pathlib import Path
from statistics import mean


def report(root):
    runs = []
    for seed in range(17001,17007):
        rows = json.loads((root/f'body_{seed}.json').read_text())
        original = json.loads((root.parent/'e17'/f'e17_{seed}.json').read_text())
        assert len(rows)==len(original)==2
        for r,ref in zip(rows,original):
            assert r['n']==ref['n']
            assert abs(r['port']['mse']-ref['mse']['issued'])<1e-10
            assert abs(r['copy']-ref['mse']['copy'])<1e-10
            size = [sum(r[name]['bytes'].values()) for name in ('port','gru')]
            assert abs(size[1]/size[0]-1)<.05
        runs.append(rows)
    print('bytes port, gru',size)
    for group in zip(*runs):
        print('copy',mean(r['copy'] for r in group))
        for model in ('port','gru'):
            print(model,*(mean(r[model][k] for r in group) for k in ('mse','p95_ms')))
        print('port beats GRU',sum(r['port']['mse']<r['gru']['mse'] for r in group))
    for i in range(2):
        vals = [json.loads((root/f'mute_{s}.json').read_text())[i]['muted']['mse']
                for s in range(17001,17007)]
        print('muted',mean(vals),'wins over port',sum(v<r[i]['port']['mse'] for v,r in zip(vals,runs)))
    print('joint',sum(all(r['port']['mse']<min(r['copy'],r['gru']['mse']) for r in pair) for pair in runs))


if __name__=='__main__':
    report(Path('results/body'))
