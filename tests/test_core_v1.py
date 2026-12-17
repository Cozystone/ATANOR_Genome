import unittest
import torch as t
from atcu.core_v1 import Core, Plastic
from experiments.core_world import preflight, draw, step, finish
from experiments.core_gate import stream


class TestCore(unittest.TestCase):
    def setUp(self):
        t.manual_seed(808)
        self.x,self.u=draw(stream(404),32)

    def test_world(self):
        self.assertEqual(preflight()['sensory'],1)

    def test_no_candidate_side_effect(self):
        c=Core()
        before={k:v.clone() for k,v in c.state_dict().items()}
        a=c.values(self.x,self.u)
        b=c.values(self.x,self.u.flip(1))
        t.testing.assert_close(a,b.flip(1))
        for k,v in c.state_dict().items():
            self.assertTrue(t.equal(v,before[k]))

    def test_no_bypass(self):
        c=Core()
        with t.no_grad():
            c.read.weight.zero_()
        a=c.values(self.x,self.u)
        t.testing.assert_close(a[:,0],a[:,1])

    def test_gradient_projection(self):
        for direct in (False,True):
            m=Plastic(Core(direct=direct))
            x,u=self.x[:1],self.u[:1,:1]
            y=step(x,u)
            s=finish(y,u)
            h,z=m.signal(x,u)
            w=t.zeros_like(m.direction,requires_grad=True)
            loss=m.loss(z+h@w,y,s)
            grad=t.autograd.grad(loss,w)[0]
            expected=-(grad*m.direction).sum()*m.direction
            t.testing.assert_close(m.change(x,u,y,s)[0],expected)

    def test_forecast_matches_actual_weight_write(self):
        for direct in (False,True):
            m=Plastic(Core(direct=direct))
            u=self.u[:1,:1]
            y=step(self.x[:1],u)
            change=m.change(self.x[:1],u,y,finish(y,u))
            expected=m.score(m.forecast(self.x,self.u,change))
            with t.no_grad():
                (m.core.body if direct else m.core.read).weight.add_(change[0].T)
            t.testing.assert_close(m.core.values(self.x,self.u),expected)
