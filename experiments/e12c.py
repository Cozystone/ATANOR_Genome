from .e12b import Synapse,nn,t,fit,run,sys


class ActionDual(Synapse):
    def __init__(self):
        nn.Module.__init__(self)
        self.key=nn.Linear(34,16,bias=False)
        self.mod=nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,4))
        self.write=nn.Sequential(nn.Linear(39,64),nn.SiLU(),nn.Linear(64,1))

    def blank(self):
        return t.eye(16,dtype=t.double),t.zeros(16,1,dtype=t.double)

    def features(self,z):
        sign,blend=self.mod(z).chunk(2,-1)
        return sign[...,None]*self.key(z).unsqueeze(-2),blend.sigmoid()

    def evidence(self,z,p,a,y):
        err=y-p[...,0].gather(-1,a[...,None]).squeeze(-1)
        inp=t.cat((z,nn.functional.one_hot(a,2).float(),y[...,None],
                   err[...,None],err.square()[...,None]),-1)
        g=nn.functional.softplus(self.write(inp))
        chosen=self.features(z)[0].gather(-2,a[...,None,None].expand(*a.shape,1,16))
        return chosen.squeeze(-2)*g,err[...,None]*g

    def change(self,state,z,p,a,y):
        inv,w=state
        key,value=self.evidence(z,p,a,y)
        key,value=key.double().reshape(16),value.double().reshape(1)
        d=inv@key
        gain=d/(1+key@d)
        return inv-t.outer(gain,d),w+t.outer(gain,value-key@w)

    def decode(self,z,q,r):
        p=z[...,-8:-4].unflatten(-1,(2,2))
        sign,blend=self.mod(z).chunk(2,-1)
        near=t.lerp(q[...,0],p[...,0]+sign*r,blend.sigmoid())
        return t.stack((near,q[...,1]),-1)


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,ActionDual,'c')
    run(seed,ActionDual,'c')
