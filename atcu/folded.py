"""Fold the recursive regression metric into the input synapses."""
import torch as t
from torch.nn import functional as F


class Folded:
    """Mixin for scalar action-contrast forecasts, one body per state."""

    def blank(self):
        projection=self.key.weight.detach().double().clone()
        return projection,projection.new_zeros(projection.size(1),1)

    def predict(self,state,z,q):
        return self.decode(z,q,(z.double()@state[1]).to(z.dtype))

    def change(self,state,z,p,a,y):
        projection,out=state
        err=y-p[...,0].gather(-1,a[...,None]).squeeze(-1)
        data=t.cat((z,F.one_hot(a,2).to(z.dtype),y[...,None],
                    err[...,None],err.square()[...,None]),-1)
        strength=F.softplus(self.write(data))
        sign=self.mod(z).chunk(2,-1)[0].gather(-1,a[...,None])
        x=(strength*sign).double().reshape(())*z.double().flatten()
        value=(err[...,None]*strength).double().reshape(())
        activation=projection@x
        feedback=projection.T@activation
        denom=1+activation@activation
        root=denom.sqrt()
        out=out+feedback[:,None]*((value-x@out.flatten())/denom)
        projection=projection-t.outer(activation,feedback)/(root*(1+root))
        return projection,out
