"""Shared action IDs. Both phases use all commands. Only the sensory support changes."""
import torch as t
from .stream import world


class Shared:
    def __init__(self, seed):
        g = t.Generator().manual_seed(seed)
        self.q = t.linalg.qr(t.randn(8,8,generator=g,dtype=t.double)).Q
        self.ops = []
        for i in (0,2,4,6):
            r = t.eye(8,dtype=t.double)
            r[i,i]=r[i+1,i+1]=0.
            r[i,i+1],r[i+1,i]=1.,-1.
            self.ops.append(self.q@r@self.q.T)
        self.ops=t.stack(self.ops)

    def embed(self,z,group):
        return z@self.q[:,2*group:2*group+6].T

    def batch(self,key,group,steps,n=128):
        g=t.Generator().manual_seed(key)
        x=self.embed(t.nn.functional.normalize(t.randn(n,6,generator=g,dtype=t.double)),group)
        a=t.randint(4,(steps,n),generator=g)
        z=x
        for u in a:
            z=(z[:,None]@self.ops[u]).squeeze(1)
        return x,a,z

    def cues(self,key,n=512):
        z,y=world(key,n,4,.8,width=6)
        x=t.cat([self.embed(z[:,:2],0),self.embed(z[:,2:],1)],1)
        a=t.randint(4,(n,4),generator=t.Generator().manual_seed(key+100))
        result=(x[:,:,None]@self.ops[a]).squeeze(2)
        return x,a,y,result


if __name__=="__main__":
    t.set_num_threads(1)
    for seed in (64101,64102,64103):
        env=Shared(seed)
        x,a,y,z=env.cues(seed+64600)
        print(int(t.linalg.matrix_rank(z).min()),float((z@t.linalg.pinv(z)@y[...,None]-y[...,None]).abs().max()))
        for i in (0,1):
            x,a,z=env.batch(64600,i,5,2048)
            print(int(t.linalg.matrix_rank(x)),a.bincount() if a.ndim==1 else a.flatten().bincount().tolist(),
                  float((t.cosine_similarity(x,z)>.8660254).double().mean()))
