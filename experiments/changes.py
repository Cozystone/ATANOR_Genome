from .field import Field,t
from itertools import permutations


def orders(seed):
    options=t.tensor([p for p in permutations(range(4)) if all(i!=j for i,j in enumerate(p))])
    return options[t.randperm(len(options),generator=t.Generator().manual_seed(seed+600000))]


if __name__=="__main__":
    t.set_num_threads(1)
    for seed in range(80801,80807):
        f=Field(seed)
        assert len(orders(seed).unique(dim=0))==9
        for change in orders(seed):
            old=f.moves
            f.moves=old[change]
            assert not (old==f.moves).all(1).any()
            p=f.starts(True)
            q=-p
            for j in range(4):
                cand=f.step(p[:,None],t.arange(4))
                a=cand.abs().sum(-1).argmin(1)
                p=f.step(p,a)
                q=f.step(q,a)
            assert f.hit(p).all() and not f.hit(q).any()
    print("9 relative changes, four-step oracle 1, opposite-start oracle path 0")
