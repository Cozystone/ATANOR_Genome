"""E04: no learner is given the camera basis, terminal state or a task identifier."""
import torch as t
from .stream import world


class Motion:
    def __init__(self, seed):
        g = t.Generator().manual_seed(seed)
        q = t.linalg.qr(t.randn(8, 8, generator=g, dtype=t.double)).Q
        self.ops = []
        for i, j in ((0,1),(1,2),(2,3),(3,0)):
            op = t.eye(8, dtype=t.double)
            op[i,i] = op[j,j] = 0.
            op[i,j], op[j,i] = 1., -1.
            self.ops.append(q @ op @ q.T)
        self.ops = t.stack(self.ops)

    def batch(self, key, group, steps, n=128):
        g = t.Generator().manual_seed(key)
        x = t.nn.functional.normalize(t.randn(n,8,generator=g,dtype=t.double))
        a = t.randint(2,(steps,n),generator=g)+2*group
        out = x
        for i in a:
            out = (out[:,None] @ self.ops[i]).squeeze(1)
        return x,a,out

    def cues(self, key, n=512):
        # Each new cue has its own path. Test reads never update the model.
        x,y = world(key,n,4,.8)
        a = t.arange(4).expand(n,-1)
        z = (x[:,:,None] @ self.ops[a]).squeeze(2)
        return x,a,y,z


if __name__ == "__main__":
    t.set_num_threads(1)
    for seed in (64000,64001,64002):
        env = Motion(seed)
        x,a,y,z = env.cues(seed+10)
        print(seed, "sign floor", y.square().mean().item())
        for h in (x,z):
            w = t.linalg.pinv(h) @ y[...,None]
            print("oracle max",float((h@w-y[...,None]).abs().max()), "min rank", int(t.linalg.matrix_rank(h).min()))
        for group in (0,1):
            x,a,z = env.batch(seed, group, 5, 2048)
            print("copy angular",float((t.cosine_similarity(x,z)>.8660254).double().mean()))
