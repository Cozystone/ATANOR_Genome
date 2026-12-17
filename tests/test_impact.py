import unittest
import torch as t
from atcu.impact import Impact, Slope
from experiments.e15 import matched


class TestImpact(unittest.TestCase):
    def test_counts(self):
        counts = [139,352,12,9]
        seq = matched(counts,11101)
        self.assertEqual([seq.count(i) for i in range(4)],counts)
        self.assertTrue(all(c<2 or i%15==0 for i,c in enumerate(seq,1)))

    def test_forecast_before_feedback(self):
        ids = t.arange(1,4)
        errors = t.tensor([[1.],[0.],[2.],[1.]])
        for cls in (Impact,Slope):
            brain = cls()
            x,y = brain.forecast(errors,ids)
            self.assertTrue((y==0).all())
            brain.observe((ids,x,y),errors)
            self.assertEqual(brain.stats[:,2].tolist(),[1.,9.,0.])
            _,est = brain.forecast(errors,ids)
            self.assertTrue(est[0]<0 and est[1]>0 and est[2]==0)

    def test_null(self):
        for cls in (Impact,Slope):
            brain = cls()
            e = t.zeros(2,9)
            ids = t.tensor([1])
            for _ in range(3):
                x,y = brain.forecast(e,ids)
                brain.observe((ids,x,y),e)
                self.assertEqual(y.item(),0)
