import unittest
import torch as t
from experiments.conjunction import Conjunction
from atcu.predictor import Modulated


class TestComposition(unittest.TestCase):
    def test_hidden_pair_never_in_training(self):
        w=Conjunction(71000)
        for w.n in (6,9,12):
            z=w.latent(8192,w.gen,False)
            self.assertFalse((z[:,[0,3]]>0).all(1).any())
            self.assertTrue((z[:,[0,3]]>0).any(0).all())
            self.assertTrue((z[:,w.n:12]==0).all())
            x,y,alt,u=w.test()
            self.assertTrue((u[:,[0,3]]>0).all())
            self.assertFalse(t.equal(x,alt))
            t.testing.assert_close(y,w.result(u[:,:12]))

    def test_probes_do_not_change_training_stream(self):
        a,b=Conjunction(71001),Conjunction(71001)
        a.test()
        a.test(False)
        for x,y in zip(a.batch(),b.batch()):
            t.testing.assert_close(x,y,atol=0,rtol=0)

    def test_predictor_receives_only_mixed_observation(self):
        m=Modulated()
        self.assertEqual(sum(p.numel() for p in m.parameters()),4608)
        x,y=Conjunction(71002).batch()
        self.assertEqual(m(x).shape,y.shape)
        self.assertFalse(any(m.buffers()))
