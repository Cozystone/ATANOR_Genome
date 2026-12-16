import unittest
import torch as t
from atcu.metric import MetricRule
from experiments.stream import world


class TestMetric(unittest.TestCase):
    @t.no_grad()
    def test_pair_dual_direction(self):
        x, y = world(11, 64, 2, .8)
        m = MetricRule("inverse")
        state = m.blank(x[:,0])
        for i in [0, 1]:
            state = m.observe(state, x[:,i], y[:,i])
        old = state[0].clone()
        state = m.observe(state,x[:,0],-y[:,0])
        delta = state[0]-old
        t.testing.assert_close((x[:,1]*delta).sum(1),t.zeros_like(y[:,1]))
        t.testing.assert_close((x[:,0]*delta).sum(1),-2*y[:,0])

    @t.no_grad()
    def test_correlation_statistic_is_label_independent(self):
        x, y = world(10, 64, 4, .95)
        m = MetricRule()
        a = b = m.blank(x[:,0])
        for i in range(4):
            a = m.observe(a,x[:,i],y[:,i])
            b = m.observe(b,x[:,i],-y[:,i])
        t.testing.assert_close(a[1],b[1])
        t.testing.assert_close(a[0],-b[0])

    @t.no_grad()
    def test_zero_exponent_is_delta(self):
        x, y = world(12, 64, 4, .8)
        m = MetricRule()
        state = m.blank(x[:,0])
        w = t.zeros_like(x[:,0])
        for i in range(4):
            z = x[:,i]
            w = w+z*(y[:,i]-(z*w).sum(1))[:,None]
            state = m.observe(state,z,y[:,i])
            t.testing.assert_close(state[0],w)
