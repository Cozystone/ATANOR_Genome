from .e13 import Contrast,t,sys,run
from .grow12 import parents,Materials,input_row,average,deepcopy


def fit(seed,cls=Contrast,tag='c'):
    base,ctx=parents(seed)
    layer=cls()
    layer.load_state_dict(t.load(f'runs/e12f_{seed}.pt',weights_only=True))
    slow=deepcopy(layer)
    opt=t.optim.Adam(layer.parameters())
    w=Materials(seed,64,2400000)
    g=t.Generator().manual_seed(seed+2500000)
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
            x=input_row(w.sense(j%3),a)
            draw=w.bits()
            if tag=='d':
                with t.no_grad():
                    scores,motor=base(x[:,None],motor)
                    a=(scores[:,0,:,0]+.97*scores[:,0,:,1]).argmax(1)
            else:
                a=draw
            buf.append((x,w.skin(),a,w.act(j%3,a)))
        x,skin,act,y=[t.stack(v,1) for v in zip(*buf)]
        with t.no_grad():
            p,h=base(x,h)
            q,k=ctx(x,p,act,y,k)
        z=layer.encode(x,skin,p,q)
        keys,vals=layer.evidence(z[:,:48],p[:,:48],act[:,:48],y[:,:48])
        weights=t.linalg.solve(t.eye(keys.size(-1))+keys.mT@keys,keys.mT@vals)
        out=layer.decode(z[:,48:],q[:,48:],layer.key(z[:,48:])@weights)
        near,far=out.gather(2,act[:,48:,None,None].expand(-1,-1,1,2)).squeeze(2).unbind(-1)
        loss=(near-y[:,48:]).square().mean()+(far[:,:-1]-out.detach()[:,1:,:,0].amax(-1)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        average(slow,layer,step)
    t.save(slow.state_dict(),f'runs/e13{tag}_{seed}.pt')
    return slow


if __name__=='__main__':
    seed=int(sys.argv[1])
    tag=sys.argv[2] if len(sys.argv)>2 else 'c'
    run(seed,fit(seed,tag=tag),tag)
