"""Aggregate by network, including failed seeds."""
import json
import sys
from pathlib import Path
from statistics import mean


def aggregate(root,tag,start):
    rows=[json.loads((root/f'{tag}_{s}.json').read_text()) for s in range(start,start+6)]
    for r in rows:
        for mode in ('live','fixed','bypass','invert','disconnect'):
            assert sum(r[mode]['need']['positions'])==r[mode]['need']['n']>0
        print(r['seed'],[k for k,v in r['gates'].items() if not v])
    print('joint',sum(all(r['gates'].values()) for r in rows))
    for phase in ('before','after'):
        print(phase,sum(all(r[phase]['gates'].values()) for r in rows),
              round(mean(r[phase]['normal']['whole'] for r in rows),5))
    for mode in ('live','fixed','bypass','invert','disconnect'):
        print(mode,'need/known/loose contact, need meal, whole, hint, bearing')
        keys=['need.hit','known.hit','loose.hit','need.meal','whole']
        if 'hint' in rows[0][mode]:
            keys+=['hint','bearing']
        def get(r,k):
            item=r[mode]
            for part in k.split('.'):
                item=item[part]
            return item
        print([round(mean(get(r,k) for r in rows),5) for k in keys])


if __name__=='__main__':
    directory=Path(sys.argv[1] if len(sys.argv)>1 else 'results/e10')
    aggregate(directory,'e10',10001)
    aggregate(directory,'e10b',10101)
    aggregate(directory,'e10c',10101)
    for seed in range(10101,10107):
        b,c=[json.loads((directory/f'e10{tag}_{seed}.json').read_text()) for tag in 'bc']
        assert b['before']==c['before'] and b['fixed']==c['fixed']
    print('B/C pre-growth reads and fixed branches identical')
