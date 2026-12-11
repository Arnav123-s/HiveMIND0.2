"""Checks of the preregistered wire null, not new scored permutations."""
import unittest
from training.fractal import round11_shuffle_null as null
from training.fractal.round7_codec import transform

class ShuffleNullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        null.init_worker()
        cls.stream = null._DATA[0]

    def test_conditional_permutation_and_determinism(self):
        a = null.shuffle_stream(self.stream,1)
        b = null.shuffle_stream(self.stream,1)
        c = null.shuffle_stream(self.stream,2)
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)
        self.assertNotEqual(a,self.stream)
        for (family,source),(label,grid) in zip(self.stream,a):
            self.assertEqual(family,label)
            b,d=transform(source);s,t=transform(grid)
            self.assertEqual(b,s)
            self.assertEqual(len(d),len(t))
            if family=="parity":self.assertEqual(grid,source)

    def test_actual_observed_and_first_draw_wire(self):
        obs=null.measure(0); draw=null.measure(1)
        self.assertEqual(obs["original"]["indexed_gain"],895)
        self.assertEqual(obs["improved"]["indexed_gain"],889)
        self.assertAlmostEqual(obs["original"]["ideal_gain"],891.217224320297,places=6)
        for build in ("original","improved"):
            for arm in ("on","off"):
                self.assertEqual(draw[build][arm]["boundary_assertions"],32)
                self.assertEqual(draw[build][arm]["exact_scales"],160)
                self.assertTrue(draw[build][arm]["sequential_cold_decode_checked"])
            self.assertAlmostEqual(draw[build]["off"]["interior_ideal_bits"],obs[build]["off"]["interior_ideal_bits"],places=6)
        self.assertAlmostEqual(draw["original"]["ideal_gain"],draw["improved"]["ideal_gain"],places=6)

    def test_null_arithmetic(self):
        m=null.metric(100,[-20,-10,0,10])
        self.assertEqual(m["null"],-5)
        self.assertEqual(m["excess"],105)
        self.assertEqual(m["p_one_sided"],.2)
        self.assertEqual(m["randomization_excess_lower"],90)
