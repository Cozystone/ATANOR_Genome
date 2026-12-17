"""Separate directional forecasts, old-risk and behavioral evidence."""
from statistics import mean
from pathlib import Path
import json
import sys


def read(root,arm,start=11101):
    return [json.loads((Path(root)/f'e16{arm}_{s}.json').read_text())
            for s in range(start,start+6)]


def direction(row):
    return all(e<min(z,swap) for z,e,swap in row['energy'])


def report(root,arm,start):
    pairs = read(root,arm,start)
    rows = sum(pairs,[])
    assert len(rows)==12 and all(len(r['old_mse'])==23 for r in rows)
    def count(test):
        return sum(all(test(r) for r in pair) for pair in pairs)
    energy = []
    for family in zip(*(r['energy'] for r in rows)):
        z,e,swap = map(sum,zip(*family))
        energy.append(round(1-e/z,4))
    print(arm,energy,count(direction),round(mean(mean(r['old_mse']) for r in rows),8),
          count(lambda r:r['transfer']),count(lambda r:r['stress']['passed']),
          count(lambda r:r['stress']['preserved']),count(lambda r:r['behavior']))
    if arm in ('b','l') or (arm=='d' and start==11101):
        a = read(root,'a',start)
        control = read(root,'f' if arm=='d' else 'r',start)
        wins = [[mean(x['old_mse'])<min(mean(y['old_mse']),mean(z['old_mse']))
                 for x,y,z in zip(*group)] for group in zip(pairs,a,control)]
        print('protection pairs',sum(map(all,wins)),'individual',sum(sum(wins,[])))


if __name__=='__main__':
    print('arm, pooled R2-zero [fast, slow, joint], direction, MSE, transfer, sets, legacy, behavior')
    for arm in sys.argv[3:]:
        report(sys.argv[1],arm,int(sys.argv[2]))
