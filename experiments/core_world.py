"""Two-tick development instrument. Never pass this module's latent data to a learner."""
import json
import torch as t


def draw(g, n, paired=False):
    def sign():
        return 2*t.randint(2, (n,1), generator=g).float()-1
    a = sign()*(.5+.5*t.rand(n,1,generator=g))
    b = 2*t.rand(n,1,generator=g)-1
    u = sign()*(.5+.5*t.rand(n,1,generator=g))
    if paired:
        a,b,u = t.cat([a,-a]),b.repeat(2,1),u.repeat(2,1)
    return t.cat([.8*a-.6*b,.6*a+.8*b],1),t.cat([u,-u],1)


def step(x,u,polarity=1.):
    a,b=x.split(1,-1)
    y=polarity*u*(.8*a+.6*b)
    z=-.6*a+.8*b
    return t.stack([.8*y-.6*z,.6*y+.8*z],-1)


def finish(y, second):
    # A delayed transducer, already in motion before second arrives.
    return t.where(.8*y[...,0]+.6*y[...,1]>0,.8,.2)


def preflight():
    g=t.Generator().manual_seed(87000)
    x,u=draw(g,4096,True)
    y=step(x,u)
    s=finish(y,u)
    assert t.equal(s,finish(y,-u))
    assert t.equal(s.flip(1),finish(step(x,u,-1),u))
    assert (s[:,0]!=s[:,1]).all()
    i=s.argmax(1)
    assert (i[:4096]!=i[4096:]).all()
    blind=(u[:,0]<0).long()
    clocks=t.arange(len(i))%2
    script=((.8*x[:,0]+.6*x[:,1])*u[:,0]<0).long()
    random=t.randint(2,i.shape,generator=g)
    out={k:(i==v).float().mean().item() for k,v in
         dict(first=0,direction=blind,clock=clocks,sensory=script,random=random).items()}
    assert all(out[k]==.5 for k in ('first','direction','clock'))
    assert out['sensory']==1 and .45<=out['random']<=.55
    return out


if __name__=='__main__':
    print(json.dumps(preflight()))
