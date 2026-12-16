"""Identical starts with two actions. Read from a different start after a detour."""
import torch as t
from .e04f import Shared, Reverse, fast, score
from .mixed import Mixed, MixedReverse


def challenge(env, seed, reverse):
    g = t.Generator().manual_seed(seed + 9000)
    x, a, q, b = [], [], [], []
    for group in ([1, 0] if reverse else [0, 1]):
        z = env.embed(t.nn.functional.normalize(t.randn(512, 6, generator=g,
                      dtype=t.double), dim=-1), group)
        actions = t.tensor([2, 3] if group else [0, 2])
        actions = actions[t.rand(512, 2, generator=g).argsort(1)]
        detour = actions.gather(1, t.randint(2,(512,1),generator=g)).flatten()
        x.append(z[:, None].expand(-1, 2, -1))
        a.append(actions)
        start = (z[:,None] @ env.ops[detour].mT).squeeze(1)
        q.append(start[:,None].expand(-1,2,-1))
        b.append(detour[:,None].expand(-1,2))
    x, a, q, b = [t.cat(parts, 1) for parts in (x,a,q,b)]
    y = (2*t.randint(2, (512,4), generator=g)-1).double()
    target = (x[:,:,None] @ env.ops[a]).squeeze(2)
    assert t.allclose((q[:,:,None] @ env.ops[b] @ env.ops[a]).squeeze(2), target)
    assert t.linalg.matrix_rank(target).min()==4
    return (x, a[None]), (q, t.stack([b,a])), y, target


def read(rule, state, w, q, y):
    old = score(state,q,y)[:2]
    for i in (2,3):
        state = rule.observe(state,w[:,i],y[:,i])
    new = score(state,q,y)
    changed = y.clone()
    changed[:,0].neg_()
    state = rule.observe(state,w[:,0],changed[:,0])
    return [old,new,score(state,q,changed)]


if __name__ == "__main__":
    t.set_num_threads(1)
    for cls in (Shared,Reverse,Mixed,MixedReverse):
        errors=[]
        for seed in range(65001,65007):
            _,_,y,z=challenge(cls(seed),seed,cls in (Reverse,MixedReverse))
            rule=fast(62101+(seed-64701)%3)
            s=rule.blank(z[:,0])
            for i in (0,1):
                s=rule.observe(s,z[:,i],y[:,i])
            errors.extend(m for group in read(rule,s,z,z,y) for m,_ in group)
        print(cls.__name__,max(errors))
