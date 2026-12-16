import unittest
import torch as t
from experiments.walk import Walk
from experiments.belt import Belt
from experiments.conflict import Conflict


class TestDiscovery(unittest.TestCase):
    def test_no_teleport(self):
        w=Walk(92101)
        for i in range(10):
            p=w.p.clone()
            w.switch(i)
            self.assertTrue(t.equal(p,w.p))
            while not w.f.hit(w.relative()):
                best=w.f.step(w.relative(),t.arange(4)).abs().sum(1).argmin()
                w.execute(best)
            p=w.p.clone()
            w.advance()
            self.assertTrue(t.equal(w.p,p))
            self.assertFalse(w.f.hit(w.relative()))

    def test_no_knowledge_flag_in_conflict_choice(self):
        w=Conflict(92102,512,800000)
        w.arrive()
        g=w.g.get_state()
        x=w.sense(1)
        w.g.set_state(g)
        w.visible=~w.visible
        w.side=1-w.side
        w.hints[:,0]=1-w.hints[:,0]
        self.assertTrue(t.equal(x,w.sense(1)))

    def test_sacrificing_food_always_costs(self):
        w=Belt(92103,512,800000)
        w.arrive()
        before=w.store.clone()
        w.act(1,w.window)
        self.assertTrue(t.equal(w.image[w.clear],w.side[w.clear]))
        self.assertTrue(t.equal(w.image[~w.clear],w.flash[~w.clear]))
        cost=w.last.clone()
        w.store=before
        w.act(1,1-w.window)
        self.assertTrue((cost<w.last).all())
        self.assertTrue(t.equal(w.image,w.flash))

    def test_paired_flip_and_chunk_consistency(self):
        from atcu.forecast import Temporal
        w=Conflict(92100,64,300000)
        w.arrive()
        state=w.g.get_state()
        x=w.sense(0)
        alt=x-2*(2*w.hints[:,0:1]-1)*w.mix[3]
        w.hints[:,0]=1-w.hints[:,0]
        w.g.set_state(state)
        t.testing.assert_close(alt,w.sense(0))
        net=Temporal()
        seq=t.randn(12,9,14)
        full,end=net(seq,None)
        h=None
        blocks=[]
        for v in seq.split(1,dim=1):
            y,h=net(v,h)
            blocks.append(y)
        t.testing.assert_close(t.cat(blocks,1),full)
        t.testing.assert_close(end,h)
