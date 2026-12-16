import unittest
from copy import deepcopy
from experiments.tide import Tide,t
from experiments.e11d import Feedback
from experiments.e11 import choose,observe


class Reversal(unittest.TestCase):
    def test_no_change_flag(self):
        a=Tide(1,512,42)
        a.arrive()
        b=deepcopy(a)
        b.reverse=True
        for j in (0,1):
            self.assertTrue(t.equal(a.sense(j),b.sense(j)))
            command=a.bits()
            b.bits()
            self.assertTrue(t.equal(a.act(j,command),b.act(j,command)))
        self.assertTrue(t.equal(a.image!=b.image,a.hit&a.clear))
        self.assertTrue(t.equal(a.food,b.food))

    def test_no_same_step_leak(self):
        t.manual_seed(9)
        net=Feedback()
        x=t.randn(4,12,14)
        p=t.randn(4,12,2,2)
        a=t.randint(2,(4,12))
        y=t.randn(4,12)
        q,h=net(x,p,a,y,None)
        k=t.zeros(1,4,32)
        for j in range(12):
            z=net.predict(x[:,j:j+1],p[:,j:j+1],k.transpose(0,1))
            t.testing.assert_close(z,q[:,j:j+1])
            k=observe(net,x[:,j],p[:,j:j+1],a[:,j],y[:,j],k)
        t.testing.assert_close(k,h)
