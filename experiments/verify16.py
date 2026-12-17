"""Integrity checks and matched first-set comparisons for E16."""
from .summary16 import read,mean,direction
import sys


def verify(root):
    for group,arms in [(11101,'abrdfl'),(11201,'adrlk')]:
        data = {arm: read(root,arm,group) for arm in arms}
        for pairs in data.values():
            assert len(pairs)==6
            for pair in pairs:
                assert len(pair)==2
                for row in pair:
                    assert len(row['old_mse'])==23 and row['updates']==34
                    assert row['behavior']==(row['transfer'] and row['stress']['passed']
                                             and row['stress']['preserved'])
        if group==11101:
            for a,b in zip(sum(data['b'],[]),sum(data['l'],[]),strict=True):
                assert {k:v for k,v in a.items() if k!='energy'}=={
                    k:v for k,v in b.items() if k!='energy'}
        for ref in ('ar','k') if group==11201 else ('ar',):
            protected = []
            for i,pair in enumerate(data['l']):
                protected.append(all(direction(r) and mean(r['old_mse'])<min(
                    mean(data[c][i][j]['old_mse']) for c in ref)
                    for j,r in enumerate(pair)))
            print(group,'L direction and protection vs',ref,sum(protected),protected)


if __name__=='__main__':
    verify(sys.argv[1])
