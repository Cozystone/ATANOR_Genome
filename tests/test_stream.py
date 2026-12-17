import unittest
from copy import deepcopy
import torch as t
from atcu.stream import Stream


class StreamTest(unittest.TestCase):
    def test_order(self):
        s = Stream(8,2)
        x = t.ones(8)
        a = t.ones(2)
        with self.assertRaises(RuntimeError):
            s.forecast(a)
        s.observe(x)
        with self.assertRaises(RuntimeError):
            s.observe(x)
        pred = s.forecast(a)
        with self.assertRaises(RuntimeError):
            s.forecast(a)
        pred.zero_()
        s.observe(x*2)
        self.assertTrue(s.fast.norm()>0 and s.read.weight.norm()>0)
        before = s.fast.clone()
        s.reset_body()
        t.testing.assert_close(s.fast,before)
        self.assertIsNone(s.h)

    def test_isolation(self):
        a = Stream(8,2)
        b = deepcopy(a)
        for s in (a,b):
            s.observe(t.ones(8))
            s.forecast(t.zeros(2))
        a.observe(t.zeros(8))
        self.assertEqual(float(b.fast.norm()),0)
        self.assertEqual(float(b.read.weight.detach().norm()),0)
        with self.assertRaises(ValueError):
            b.observe(t.full((8,),float('nan')))
