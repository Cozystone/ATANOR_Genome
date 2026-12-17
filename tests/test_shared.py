import unittest
from copy import deepcopy
from weave.response_field import ResponseField,t
from weave.shared_test import internal,step


class SharedTest(unittest.TestCase):
    def test_online_matches_dual(self):
        net = ResponseField().double()
        x = t.randn(8,dtype=t.double)
        for width in (1,17,576):
            y = t.randn(8,width,dtype=t.double)
            t.testing.assert_close(net.infer(x,y,-x),net(x,y,-x))

    def test_intervention_isolated(self):
        net = ResponseField().double()
        opt = t.optim.Adam(net.parameters())
        record = t.randn(12,dtype=t.double),t.randn(12,5,dtype=t.double)
        step(net,opt,record)
        frozen = deepcopy((net.state_dict(),opt.state_dict()))
        *_,answer = internal(net,opt,record,record)
        self.assertGreater(answer.norm().item(),0)
        t.testing.assert_close(frozen,(net.state_dict(),opt.state_dict()),rtol=0,atol=0)

    def test_output_permutation(self):
        net = ResponseField().double()
        x,y = t.randn(8,dtype=t.double),t.randn(8,19,dtype=t.double)
        pred = net.infer(x,y,-x)
        t.testing.assert_close(net.infer(x,y.flip(1),-x),pred.flip(1))
