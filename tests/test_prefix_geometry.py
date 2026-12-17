import torch as t
from experiments.prefix_geometry import estimate

def test_prefix():
    rng=t.Generator().manual_seed(4)
    z=t.randn(12,5,2,generator=rng,dtype=t.float64)
    y=t.randn(12,5,1,generator=rng,dtype=t.float64)
    out=estimate(z,y)
    assert not out[0].any()
    for i in range(1,len(z)):
        x=z[:i].transpose(0,1)
        c=x.mT@x
        ridge=c.diagonal(dim1=1,dim2=2).mean(1)/i
        slope=t.linalg.solve(c+ridge[:,None,None]*t.eye(2),x.mT@y[:i].transpose(0,1))
        t.testing.assert_close(out[i],(z[i,None].transpose(0,1)@slope).squeeze(1))
    y[5:]+=100
    t.testing.assert_close(out[:6],estimate(z,y)[:6])
    assert not estimate(t.zeros_like(z),y).any()
