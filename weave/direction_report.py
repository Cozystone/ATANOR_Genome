from statistics import mean
import json
from pathlib import Path


def report(root,prefix="direction"):
    rows = [json.loads((root/f'{prefix}_{s}.json').read_text()) for s in range(17001,17007)]
    def passes(r,domain):
        entry = r['weave'][domain]
        return entry['drift']<.01 and all(
            order['after']-order['first']<.05 and
            order['final']<min(c[domain]['orders'][i]['final'] for key,c in r.items() if key!='weave')
            for i,order in enumerate(entry['orders']))
    for key in rows[0]:
        print(key,'time',round(mean(r[key].get('seconds',0) for r in rows),3))
        for domain in ('body','internal'):
            ds = [r[key][domain] for r in rows]
            seq = [o for d in ds for o in d['orders']]
            print(domain,*(round(mean(o[k] for o in seq),6) for k in ('first','after','final')),
                  'drift',format(mean(d['drift'] for d in ds),'.3g'))
    print('joint',sum(all(passes(r,d) for d in ('body','internal')) for r in rows))


if __name__=='__main__':
    for prefix in ('direction','cpu'):
        report(Path('results/direction'),prefix)
