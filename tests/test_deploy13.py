import unittest
from experiments.e13v import Quadratic,Expanded,t
from experiments.deploy13 import Adapted


class Deployment(unittest.TestCase):
    def test_symmetric_lift(self):
        net=Expanded()
        key=net.key
        net.key=Quadratic(key)
        x=t.randn(9,34)
        lin=key(x)
        gram=lin@lin.T
        lifted=net.key(x)
        self.assertEqual(net.blank()[0].shape,(152,152))
        t.testing.assert_close(lifted@lifted.T,gram+gram.square(),atol=1e-4,rtol=1e-5)

    def test_gain_no_static_frames(self):
        w=Adapted(1,1,0)
        w.clock=0
        w.sample(4)
        w.prepare(21,False)
        for j in range(8):
            w.arrive()
            z=w.skin()
            self.assertEqual(w.count,j+1)
            t.testing.assert_close(z.square().sum(),w.energy/w.count)
            w.act(0,w.bits())
