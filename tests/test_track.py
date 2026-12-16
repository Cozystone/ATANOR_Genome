import unittest
from copy import deepcopy
from experiments.track import Track, t


class Contact(unittest.TestCase):
    def test_walk_and_contact(self):
        w=Track(10000,256,0)
        for _ in range(6):
            start=w.x.clone()
            w.arrive()
            self.assertTrue(t.equal(w.x,start))
            w.act(0,t.ones_like(start))
            self.assertTrue(t.equal(w.x,(start+1)%4))
            clone=deepcopy(w)
            old=w.block.clone()
            hit=((w.x+1)%4==old).long()
            w.act(1,hit)
            clone.act(1,1-hit)
            self.assertTrue(w.hit.all())
            self.assertFalse(clone.hit.any())
            self.assertTrue(t.equal(old,clone.block))
            self.assertTrue((old!=w.block).all())
            self.assertTrue((w.block[w.clear]==w.food[w.clear]).all())
            w.act(2,w.image)
            self.assertTrue((w.x[w.clear]==w.food[w.clear]).all())

    def test_no_future_sensor(self):
        w=Track(10000,256,0)
        w.arrive()
        other=deepcopy(w)
        other.food=(other.food+2)%4
        for j in range(2):
            self.assertTrue(t.equal(w.sense(j),other.sense(j)))
            a=w.bits()
            other.bits()
            w.act(j,a)
            other.act(j,a)
        m=w.hit&w.clear
        self.assertTrue(m.any())
        self.assertTrue((w.image[m]!=other.image[m]).all())
        self.assertTrue(t.equal(w.image[~m],other.image[~m]))
