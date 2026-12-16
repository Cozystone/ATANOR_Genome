import unittest
import torch as t
from atcu.agent import EventAgent
from atcu.motor_basis import MotorBasis
from experiments.e04 import fast
from experiments.field import Field
from experiments.e08 import rollout


class CheckedField(Field):
    def step(self,p,a):
        v=super().step(p,a)
        if not self.history:
            self.start=p.clone()
        self.history.append(v.clone())
        self.touched |= self.held(v)
        return v

    def sense(self,p,g):
        assert not self.held(p).any()
        self.rendered.append(p.clone())
        return super().sense(p,g)


class FieldTest(unittest.TestCase):
    def test_training_excludes_hidden_cells(self):
        f=CheckedField(81700)
        f.touched=t.zeros(512,dtype=t.bool)
        f.history=[]
        f.rendered=[]
        f.sample()
        kept=(~f.touched).nonzero().flatten()[:128]
        self.assertTrue(t.equal(f.start[kept],f.rendered[0]))
        self.assertTrue(t.equal(f.history[0][kept],f.rendered[1]))
        self.assertFalse(f.held(t.stack(f.history)[:,kept]).any())
        self.assertTrue(f.touched.any())

    def test_safe_calibration_and_ceiling(self):
        f=Field(81701)
        p=f.starts(False)
        self.assertEqual(int((~f.held(f.step(p[:,None],t.arange(4))).any(1)).sum()),12)
        p=f.starts(True)
        for _ in range(4):
            self.assertFalse(f.hit(p).any())
            v=f.step(p[:,None],t.arange(4))
            p=v[t.arange(4),v.abs().sum(-1).argmin(1)]
        self.assertTrue(f.hit(p).all())

    def test_initial_identity_and_frozen_read(self):
        t.set_num_threads(1)
        f=Field(81702)
        m=EventAgent()
        m.requires_grad_(False)
        burst=m.encode(f.sense(f.starts(False)[0].expand(128,2,2),f.rng))
        h=burst[:4,0]
        a=t.arange(4)
        before=m.move(h,a)
        m.move=MotorBasis(m.move,burst,fast(62101))
        t.testing.assert_close(m.move(h,a),before)
        m.move.observe(burst[0],a[0],burst[1])
        coeff=m.move.coeff.clone()
        t.testing.assert_close(coeff.sum(1),t.ones(4,dtype=t.double))
        count=m.move.span.count
        rollout(m,f,True,True)
        self.assertEqual(count,m.move.span.count)
        self.assertTrue(t.equal(coeff,m.move.coeff))
