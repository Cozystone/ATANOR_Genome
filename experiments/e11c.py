import sys
from .learn11 import Correction,nn,t,fit,load
from .e11 import run


class Product(Correction):
    def __init__(self):
        super().__init__()
        self.out=nn.Linear(64,4)
        self.left=nn.Linear(32,64)
        self.right=nn.Linear(18,64)

    def predict(self,x,p,prior):
        z=self.left(prior).tanh()*self.right(t.cat((x,p.flatten(-2)),-1)).tanh()
        return p+self.out(z).reshape_as(p)


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,load(seed)[1],Product,'c')
    run(seed,'c',Product)
