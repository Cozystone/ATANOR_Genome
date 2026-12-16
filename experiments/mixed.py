"""One shared operation destroys a component in both sensor subspaces."""
import torch as t
from .shared import Shared
from .e04f import Reverse


class Mixed(Shared):
    def __init__(self,seed):
        super().__init__(seed)
        v=self.q[:,2]
        self.ops[1]=t.eye(8,dtype=t.double)-v[:,None]*v[None,:]


class MixedReverse(Reverse, Mixed):
    pass


if __name__=="__main__":
    t.set_num_threads(1)
    for cls in (Shared, Reverse, Mixed, MixedReverse):
        scores=[]
        for seed in range(64801,64807):
            env=cls(seed)
            x,a,y,z=env.cues(seed+1000)
            assert int(t.linalg.matrix_rank(z).min())==4
            assert (env.ops[1].trace()<7.5 and t.linalg.matrix_rank(env.ops[1])==7) == (cls in (Mixed,MixedReverse))
            for group in (0,1):
                x,a,z=env.batch(seed+2000+group,group,5,2048)
                scores.append(float((t.cosine_similarity(x,z)>3**.5/2).double().mean()))
        print(cls.__name__,min(scores),max(scores))
