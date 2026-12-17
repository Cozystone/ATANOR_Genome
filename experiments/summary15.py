"""Paired gates. Risk triples contain count, zero SSE and model SSE."""
from pathlib import Path
import json
import sys


def report(root,arm):
    pairs = [json.loads((Path(root)/f'e15{arm}_{seed}.json').read_text())
             for seed in range(11101,11107)]
    rows = sum(pairs,[])
    def count(fn):
        return sum(all(fn(r) for r in pair) for pair in pairs)
    def both(r):
        _,f,s,j = r['choices']
        return f+j>0 and s+j>0
    def positive(r,key):
        return all(n and loss<zero for n,zero,loss in r[key])
    print(arm,'transfer, sets, legacy, behavior, both',count(lambda r:r['transfer']),
          count(lambda r:r['stress']['passed']),count(lambda r:r['stress']['preserved']),
          count(lambda r:r['behavior']),count(both))
    for key in ('risk','audit'):
        if key not in rows[0]:
            continue
        scores = []
        for group in zip(*(r[key] for r in rows)):
            n,z,e = map(sum,zip(*group))
            scores.append(round(1-e/z,5) if z else None)
        print(key,scores,count(lambda r:positive(r,key)))
    print('choices',list(map(sum,zip(*(r['choices'] for r in rows)))),
          'joint',count(lambda r:r['behavior'] and both(r) and positive(r,'risk')
                        and ('audit' not in r or positive(r,'audit'))))


if __name__=='__main__':
    for tag in sys.argv[2:]:
        report(sys.argv[1],tag)
