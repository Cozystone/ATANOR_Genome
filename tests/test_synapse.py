import unittest
from atcu.synapse import Synapse,t
from experiments.materials import Materials


class Plasticity(unittest.TestCase):
    def test_parallel_is_causal_online(self):
        from experiments.e12e import Interaction
        from experiments.e12c import ActionDual
        from experiments.e12f import Contrast
        for cls in (Synapse,ActionDual,Interaction,Contrast):
            self.compare(cls)

    def compare(self,cls):
        t.manual_seed(111)
        layer=cls().double()
        z,p,q,y=[t.randn(1,24,*shape,dtype=t.double) for shape in [(34,),(2,2),(2,2),()]]
        a=t.randint(2,(1,24))
        out=layer(z,p,q,a,y)
        state=layer.blank()
        for j in range(24):
            live=layer.predict(state,z[:,j],q[:,j])
            t.testing.assert_close(out[:,j],live)
            state=layer.change(state,z[:,j],p[:,j],a[:,j],y[:,j])
        out.square().mean().backward()
        for param in layer.parameters():
            self.assertTrue(t.isfinite(param.grad).all() and param.grad.abs().sum()>0)

    def test_complement(self):
        a,b=[Materials(123,128,456) for _ in range(2)]
        for i,w in enumerate((a,b)):
            w.sample(4,bool(i))
            w.arrive()
        self.assertTrue(t.equal(a.skin(),b.skin()))
        self.assertTrue((a.reverse!=b.reverse).all())
        for j in (0,1):
            self.assertTrue(t.equal(a.sense(j),b.sense(j)))
            for w in (a,b):
                w.act(j,w.bits())
        self.assertTrue(t.equal(a.image!=b.image,a.hit&a.clear))
