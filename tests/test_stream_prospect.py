import copy
import unittest
import numpy as np
from experiments.contact_learner import Learner
from experiments.stream_prospect import Context, Prospect
from experiments.prospect_trace import branch, step
from experiments.contact_stream import observe
from experiments.contact_world.world import ContactWorld


class TestProspect(unittest.TestCase):
    def setUp(self):
        m = Learner(1, True, "metric")
        m.fast = np.zeros(70)
        self.actor = Context(m)

    def test_fork_does_not_train_parent(self):
        w = ContactWorld()
        s, b, _ = w.reset(86)
        x = observe(s, b)
        for _ in range(12):
            x, _ = step(self.actor, w, x)
        pristine = copy.deepcopy(self.actor)
        tick = w._h.tick
        branch(self.actor, w, x, -1)
        self.assertEqual(tick, w._h.tick)
        np.testing.assert_array_equal(pristine.h, self.actor.h)
        self.assertEqual(self.actor.decide(x), pristine.decide(x))

    def test_command_indifference_before_learning(self):
        x = np.zeros(69)
        pred = self.actor.model.predict(x, np.linspace(-1, 1, 16))
        np.testing.assert_array_equal(self.actor.score(pred[:, :69]), np.zeros(16))

    def test_change_observed_after_decision(self):
        x = np.ones(69) * 0.4
        y = x.copy()
        y[-2] = 0.6
        twin = copy.deepcopy(self.actor)
        self.assertEqual(self.actor.decide(x), twin.decide(x))
        self.actor.update(x, 0.2, y)
        twin.update(x, 0.2, x)
        self.assertNotEqual(self.actor.mass[1], twin.mass[1])
        self.assertFalse(np.array_equal(self.actor.h, twin.h))
