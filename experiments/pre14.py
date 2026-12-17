"""Exploratory pre-life check. Does not waive any legacy gate."""
from .e14 import model,t
from .e13 import Trial,json

if __name__ == '__main__':
    t.set_num_threads(1)
    rows = {}
    for seed in range(11101,11107):
        b = Trial(seed, model(seed,'a'), False)
        rows[seed] = b.old_read(seed)
    print(json.dumps(rows, indent=2))
