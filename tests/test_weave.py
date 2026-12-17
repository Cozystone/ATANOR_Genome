import unittest
import torch as t
from weave.neural import Weave


class TestField(unittest.TestCase):
    def test_no_hidden_state_or_recurrence(self):
        net = Weave(7)
        self.assertFalse(any(isinstance(m,(t.nn.RNNBase,t.nn.RNNCellBase))
                             for m in net.modules()))
        self.assertEqual(list(net.buffers()),[])
        x,a = t.rand(2,6,8,3),t.randn(2,7)
        y = net(x,a)
        net(t.rand_like(x),-a)
        t.testing.assert_close(net(x,a),y,rtol=0,atol=0)
        t.testing.assert_close(net(x.flip(0),a.flip(0)).flip(0),y)

    def test_no_invented_content_on_flat_patch(self):
        net = Weave(1)
        x = t.ones(3,6,8,3)
        t.testing.assert_close(net(x,t.randn(3,1)),x)

    def test_both_paths_learn(self):
        net = Weave(1)
        net(t.rand(3,6,8,3),t.randn(3,1)).square().mean().backward()
        for branch in (net.local,net.command,net.edges):
            self.assertTrue(all(p.grad.abs().sum()>0 for p in branch.parameters()))
