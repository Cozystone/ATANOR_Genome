"""Full prospective replication driver. Refuse to replace existing checkpoints."""
from pathlib import Path
import sys
from .base11 import t,run as grow_base
from .e11f import Context,fit as grow_context,load
from .e12f import Contrast,fit as grow_plastic
from .e13c import fit
from .e13 import run
from .deploy13 import assess


def reproduce(seed):
    root=Path('runs')
    root.mkdir(exist_ok=True)
    for tag in ('base','e11f','e12f','e13d','e13h','e13cross'):
        if any(root.glob(f'{tag}_{seed}.*')):
            raise FileExistsError(f'{tag}_{seed}: run in a fresh clone to preserve existing outputs')
    state=grow_base(seed,True,True,True)
    t.save(state,root/f'base_{seed}.pt')
    grow_context(seed,load(seed)[1],Context,'f')
    grow_plastic(seed,Contrast,'f')
    net=fit(seed,tag='d')
    run(seed,net,'h',live='composite',audit=True)
    assess(seed,net,'cross')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        reproduce(int(arg))
