import unittest
from experiments.cross13 import Crossed,Field,t
from experiments.e13 import Local


class Generalization(unittest.TestCase):
    def test_complement_never_changes_precontact_sensors(self):
        for cls in (Field,Crossed):
            a,b=[cls(11101,128,123) for _ in range(2)]
            for i,w in enumerate((a,b)):
                w.sample(4)
                w.prepare(42,bool(i))
                w.arrive()
            self.assertTrue((a.reverse!=b.reverse).all())
            for j in range(2):
                self.assertTrue(t.equal(a.skin(),b.skin()))
                self.assertTrue(t.equal(a.sense(j),b.sense(j)))
                for w in (a,b):
                    w.act(j,w.bits())
            self.assertTrue(t.equal(a.image!=b.image,a.hit&a.clear))

    def test_shift_nearest_wrong(self):
        w=Crossed(1,1,2)
        w.sample(4)
        w.prepare(42,False)
        sets=[]
        for flag in (False,True):
            w.exchange=flag
            rows=[]
            for _ in range(64):
                w.arrive()
                rows.append((w.texture,w.reverse.clone()))
            sets.append([t.cat(r) for r in zip(*rows)])
        (x,a),(y,b)=sets
        self.assertTrue((a[(y@x.T).argmax(1)]!=b).all())
        self.assertTrue(t.equal(y@w.basis[0,0]>0,b))

    def test_matrix_free_control(self):
        model=Local()
        self.assertIsNone(model.blank()[0])
