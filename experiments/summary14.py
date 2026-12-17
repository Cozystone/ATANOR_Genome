"""Pair gates across complementary worlds. Never drop a silent seed."""
from pathlib import Path
import sys
import json
import statistics


def report(root, tag):
    flags = []
    meals = []
    active = []
    for seed in range(11101, 11107):
        stem = Path(root)/f'e14{tag}_{seed}'
        rows, roles = [json.loads(Path(str(stem)+suffix+'.json').read_text())
                       for suffix in ('','_roles')]
        assert len(rows) == len(roles) == 2
        pair = []
        for row, role in zip(rows, roles):
            old = row['stress']
            joint = row['transfer'] and old['passed']
            all_old = joint and old['preserved']
            turnover = any(e['cut'] for e in row.get('connections',[])[1:]) and any(
                e['returning'] for e in row.get('connections',[])[1:])
            pair.append((joint, old['preserved'], all_old, role['passed'], turnover,
                         all_old and role['passed'] and turnover))
            meals.append(row['kept']['meal'])
            active.append(role['active'])
        flags.append(list(map(all, zip(*pair))))
    print(tag, *map(sum, zip(*flags)), round(statistics.mean(meals),4),
          min(active), max(active), 'full', [11101+i for i,r in enumerate(flags) if r[-1]])


if __name__ == '__main__':
    print('arm joint legacy behavior roles turnover full mean_field min_active max_active')
    for tag in sys.argv[2:]:
        report(sys.argv[1], tag)
