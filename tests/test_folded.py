import unittest
from experiments.e13g import FoldedContrast,t,Contrast


class Factor(unittest.TestCase):
    @t.no_grad()
    def test_equivalence(self):
        rng=t.Generator().manual_seed(13)
        t.manual_seed(13)
        old=Contrast().double()
        new=FoldedContrast().double()
        new.load_state_dict(old.state_dict())
        a,b=old.blank(),new.blank()
        for i in range(3072):
            z=t.randn(1,1,34,dtype=t.double,generator=rng)
            act=t.randint(2,(1,1),generator=rng)
            y=t.randn(1,1,dtype=t.double,generator=rng)
            p,q=z[..., -8:].reshape(1,1,2,2,2).unbind(2)
            if i%32==0:
                t.testing.assert_close(old.predict(a,z,q),new.predict(b,z,q),rtol=0,atol=1e-8)
            a=old.change(a,z,p,act,y)
            b=new.change(b,z,p,act,y)
        key=old.key.weight
        t.testing.assert_close(b[0].T@b[0],key.T@a[0]@key,rtol=0,atol=1e-8)
        t.testing.assert_close(b[1],key.T@a[1],rtol=0,atol=1e-8)
