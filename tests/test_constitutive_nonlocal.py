# -*- coding: utf-8 -*-
"""
The provisions for a non-local damage model (plans/PLAN_constitutive_interface_2026-10-30.md §2.8,
Stage 3).

No non-local model exists, and the averaging kernel is future work. Stage 3 builds four provisions so
that adding them later does not change interfaces every model uses. This test checks three of them
on the Mott ring deck (17-00_ring2d_mott_steel.json); the fourth, the scratch block sized from
the declarations, is checked by test_constitutive_layout.py (test_props_and_scratch).

1. A deck whose material uses a model that declares non-local fields is refused at load time with
   DeckRefusedError, and the message names the missing feature. The test declares the fields on the
   Johnson-Cook damage model for the duration of the test, which the ring uses. A non-local field
   outside registry.NONLOCAL_KEYS raises.
2. The hash-grid builder takes the cell size as an argument (SolidStep.make_hash_grid). A grid of a
   further cell size, 2.37 h, is built over the ring's particles and queried by a kernel, and every
   particle's neighbour count within that radius equals the count of a k-d tree (scipy). The radius
   is not a multiple of the particle spacing, so that no pair lies at the radius itself.
3. The source phase udamage_source has the signature of §3 and compiles in a kernel.

What the test does not establish: the cost of a grid at a larger radius, and anything about a
non-local average itself.
"""
import dataclasses
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from warp_sph import WarpSPHSolver
from warp_sph.solver import DeckRefusedError
from warp_sph.constitutive import registry as R
from warp_sph.constitutive import udamage_source

DECK = scene("17-00_ring2d_mott_steel.json")


@wp.kernel
def count_kernel(grid: wp.uint64, x: wp.array(dtype=wp.vec3), r: float,
                 out: wp.array(dtype=int)):
    i = wp.tid()
    xi = x[i]
    n = int(0)
    q = wp.hash_grid_query(grid, xi, r)
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if j != i and wp.length(x[j] - xi) < r:
            n += 1
    out[i] = n


@wp.kernel
def source_kernel(cm: wp.array2d(dtype=float), hsv: wp.array2d(dtype=float),
                  hscr: wp.array2d(dtype=float)):
    i = wp.tid()
    udamage_source(1.0e-3, 0.0, wp.mat33(), 0.0, 293.0, wp.mat33(), wp.mat33(),
                   cm, 0, 0, hsv, 5, hscr, 0, i)


class TestNonlocalProvisions(unittest.TestCase):

    def test_deck_with_nonlocal_model_is_refused(self):
        key = ("damage", 1)
        orig = R.REGISTRY[key]
        R.REGISTRY[key] = dataclasses.replace(orig, nonlocal_fields={
            "source": "d_src", "target": "d_avg", "length": "nonlocalLength",
            "weight": "gauss", "normalised": True, "neighbours": "same_material"})
        try:
            with self.assertRaises(DeckRefusedError) as cm:
                WarpSPHSolver(DECK, device="cuda:0")
            self.assertIn("non-local", str(cm.exception))
            self.assertIn("johnson_cook", str(cm.exception))
            R.REGISTRY[key] = dataclasses.replace(orig, nonlocal_fields={"radius": 1.0})
            with self.assertRaises(ValueError):
                R.nonlocal_models({"damage": [1]})
        finally:
            R.REGISTRY[key] = orig
        self.assertEqual(R.nonlocal_models({"damage": [1]}), [])

    def test_grid_of_a_further_cell_size(self):
        from scipy.spatial import cKDTree
        s = WarpSPHSolver(DECK, device="cuda:0")
        x = s.x.numpy()
        r = 2.37 * float(s.h)
        g = s.make_hash_grid(np.ptp(x, axis=0), r)
        g.build(points=s.x, radius=r)
        out = wp.zeros(s.num_particles, dtype=int)
        wp.launch(count_kernel, dim=s.num_particles, inputs=[g.id, s.x, r, out])
        tree = cKDTree(x.astype(np.float64))
        ref = np.array([len(p) - 1 for p in tree.query_ball_point(x.astype(np.float64), r)])
        got = out.numpy()
        self.assertGreater(ref.mean(), 10.0)
        self.assertTrue(np.array_equal(got, ref),
                        f"{int((got != ref).sum())} of {len(ref)} counts differ")

    def test_source_phase_compiles(self):
        cm = wp.zeros((1, 116), dtype=float)
        hsv = wp.zeros((13, 4), dtype=float)
        hscr = wp.zeros((1, 4), dtype=float)
        wp.launch(source_kernel, dim=4, inputs=[cm, hsv, hscr])
        wp.synchronize()


if __name__ == "__main__":
    unittest.main(verbosity=2)
