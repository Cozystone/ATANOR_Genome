import unittest
import torch as t
from atcu.genome import recipe, digest
from atcu.development import factory
from experiments.e14 import Developing


class DevelopmentTests(unittest.TestCase):
    def test_fingerprint(self):
        x = t.arange(8)
        self.assertEqual(digest(dict(x=x,b=1)),digest(dict(b=1,x=x.clone())))
        for y in (x.float(), x+1, x.reshape(2,4)):
            self.assertNotEqual(digest(x),digest(y))
        spec, key = recipe()
        self.assertEqual(len(key),64)
        self.assertEqual(factory(spec['variant']).__name__,spec['gate'])

    def test_shared_gain(self):
        w = t.randn(16,1)
        info = t.rand(16)
        for arm in 'bcd':
            dev = factory(arm)(16,1)
            a = dev(w,info)
            self.assertTrue(t.allclose(a.flip(0),dev(w.flip(0),info.flip(0))))
            self.assertTrue(t.isfinite(dev(w*0,info*0)).all())
            if arm == 'd':
                self.assertGreater(float(a.detach().max()),0)

    def test_reactivation_across_regimes(self):
        net = Developing()
        net.trace = [t.tensor([i in (0,1536)]) for i in range(4608)]*2
        for life in net.transitions():
            self.assertEqual(life[0]['born'],1)
            self.assertEqual(life[1]['born'],0)
            self.assertEqual(life[1]['returning'],1)
            self.assertEqual(life[1]['cut'],1)
