"""One WEAVE intervention basis for vector observations of any width."""
from .neural import command_path,nn,t


class ResponseField(nn.Module):
    def __init__(self):
        super().__init__()
        self.command = command_path(1)

    def keys(self,x):
        z = x.reshape(-1,1)
        return self.command(z)-self.command(z.new_zeros(1,1))

    def forward(self,x,change,query):
        # Small-batch dual of the normal equations; gradients train the basis.
        k = self.keys(x)
        system = k@k.T+t.eye(len(k),device=k.device,dtype=k.dtype)
        return (self.keys(query)@k.T)@t.linalg.solve(system,change)

    def empty(self,width):
        w = next(self.parameters())
        return (t.eye(32,device=w.device,dtype=w.dtype),w.new_zeros(32,width))

    @t.no_grad()
    def write(self,state,x,change):
        inv,weights = state
        k = self.keys(x).flatten()
        d = inv@k
        gain = d/(1+k@d)
        return inv-t.outer(gain,d),weights+t.outer(gain,change-k@weights)

    @t.no_grad()
    def infer(self,x,change,query):
        state = self.empty(change.shape[-1])
        for u,v in zip(x,change,strict=True):
            state = self.write(state,u,v)
        return self.keys(query)@state[1]
