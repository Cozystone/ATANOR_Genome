import sys
from .e11c import Product,nn,t,fit,load,run


class Feedback(Product):
    def __init__(self):
        super().__init__()
        self.core=nn.GRU(23,32,batch_first=True)

    def forward(self,x,p,a,y,h):
        err=y-p[...,0].gather(-1,a[...,None]).squeeze(-1)
        z=t.cat((x,p.flatten(-2),nn.functional.one_hot(a,2).float(),y[...,None],
                 err[...,None],err.square()[...,None]),-1)
        state,h1=self.core(z,h)
        start=t.zeros_like(state[:,:1]) if h is None else h.transpose(0,1)
        prior=t.cat((start,state[:,:-1]),1)
        return self.predict(x,p,prior),h1


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,load(seed)[1],Feedback,'d')
    run(seed,'d',Feedback)
