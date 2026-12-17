"""A feed-forward field of learned local sensor-command interactions."""
import torch as t


class Field:
    def __init__(self, motors, bins):
        self.bins = bins
        n = 8*(1+motors*bins)+1
        self.gram = t.eye(n,dtype=t.double)
        self.cross = t.zeros(n,dtype=t.double)
        self.weight = t.zeros_like(self.cross)

    def design(self,previous,current,commands):
        # HWC. All directions compete under the same objective.
        padded = t.nn.functional.pad(current.permute(2,0,1)[None],
                                     (1,1,1,1),mode='replicate')[0]
        h,w,c = current.shape
        neighbors = t.stack([padded[:,i:i+h,j:j+w].permute(1,2,0)
                             for i in range(3) for j in range(3) if (i,j)!=(1,1)],-1)
        contrast = (neighbors-current[...,None]).reshape(-1,8)
        motor = commands.reshape(self.bins,-1,commands.size(-1)).mean(1).flatten()
        terms = (contrast[:,:,None]*motor).flatten(1)
        return t.cat((contrast,terms,(current-previous).reshape(-1,1)),1).double()

    def predict(self,design,current):
        return current+(design@self.weight).reshape_as(current)

    def learn(self,design,current,outcome):
        self.gram.addmm_(design.T,design)
        self.cross.addmv_(design.T,(outcome-current).flatten().double())
        self.weight = t.cholesky_solve(self.cross[:,None],
                                       t.linalg.cholesky(self.gram)).flatten()
