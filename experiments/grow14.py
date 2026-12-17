from .e13v import Expanded,Quadratic,t,sys
from .grow12 import parents,Materials,input_row,average,deepcopy
from atcu.development import Development,factory


def source(seed):
    layer=Expanded()
    layer.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    layer.key=Quadratic(layer.key)
    return layer.requires_grad_(False)


def fit(seed,tag="b"):
    base,ctx=parents(seed)
    layer=source(seed)
    dev=factory(tag)(layer.key.width,seed)
    slow=deepcopy(dev)
    opt=t.optim.Adam(dev.parameters())
    w=Materials(seed,64,3400000)
    g=t.Generator().manual_seed(seed+3500000)
    rev=t.zeros(16,dtype=t.bool)
    a=w.bits()
    h=k=None
    for step in range(1,501):
        w.sample(4)
        buf=[]
        motor=h
        for j in range(96):
            if j%3==0:
                w.arrive()
                w.texture[:16]=0
                rev=rev^(t.rand(16,generator=g)<1/64)
                w.reverse[:16]=rev
            obs=w.sense(j%3)
            x=input_row(obs,a)
            with t.no_grad():
                scores,motor=base(x[:,None],motor)
                a=(scores[:,0,:,0]+.97*scores[:,0,:,1]).argmax(1)
            skin=w.skin()
            y=w.act(j%3,a)
            buf.append((x,skin,a,y))
        x,skin,act,y=[t.stack(v,1) for v in zip(*buf)]
        with t.no_grad():
            p,h=base(x,h)
            q,k=ctx(x,p,act,y,k)
        z=layer.encode(x,skin,p,q)
        keys,vals=layer.evidence(z[:,:48],p[:,:48],act[:,:48],y[:,:48])
        # Dual form, so the factorization is only 48 by 48.
        gram=t.eye(48)+keys@keys.mT
        basis=dev.basis()
        design=keys@basis
        solved=t.linalg.solve(gram,design)
        weights=solved.mT@vals
        gain=dev(weights,(design*solved).sum(1))
        out=layer.decode(z[:,48:],q[:,48:],(layer.key(z[:,48:])@basis)@(weights*gain))
        near=out[...,0].gather(-1,act[:,48:,None]).squeeze(-1)
        loss=(near-y[:,48:]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        average(slow,dev,step)
    t.save(slow.state_dict(),f'runs/e14{tag}_{seed}.pt')


if __name__=='__main__':
    fit(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "b")
