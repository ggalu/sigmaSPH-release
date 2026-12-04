# -*- coding: utf-8 -*-
"""
Verification: the volume-ratio cut of the neighbour list (Contact.maxVolumeRatio).

The question.  An expanded detonation-product particle keeps the smoothing length of its
undeformed state, while its volume, which is its quadrature weight V_j, grows by a factor of 50
to more than 1000.  At a metal particle such a neighbour dominates the sums of the volume rate,
the velocity gradient and the pair force, and in the 3D EFP decks this collapsed single copper
particles to up to 14 times their reference density (reports/collapse_expanded_products_
2026-10-25.md).  With Contact.maxVolumeRatio R > 0 the neighbour list leaves out every pair of
two different materials whose volumes differ by more than R, and the shift, which queries the
grid itself, leaves out the same pairs (CODE_DESCRIPTION §6.8).  This module measures three
things on a 3D block of 12 x 8 x 8 cells, h = 3 dx0, whose half x > 6 dx0 is a second material:

1. Which pairs the list holds when the second material's volumes are 100 times those of the
   first and R = 50.  The list must equal a brute-force enumeration of the pairs within 0.9 h
   with every pair across the two materials removed, and must keep every pair within one
   material.  The same block without the key is the control: it must hold the pairs across the
   materials, so that a quiet result cannot come from a list that never saw them.
2. That the key changes nothing when no pair exceeds the ratio: with volumes 2 times larger and
   R = 50, ten steps from random velocities give positions, velocities and volumes that are
   bit-identical to those of the same block without the key.  A larger contrast is not used
   here, because a block whose volumes sum to many times the kernel volume is far from
   equilibrium: with a factor of 10 its volumes leave the range of the ratio within a few steps,
   so that the two runs differ for a reason that the test does not ask about.
3. That the cut is not symmetric by accident: with R = 50 and the ratio 100, no pair across the
   materials is left in either direction (i in the first material and j in the second, and the
   reverse), so that the pair force stays antisymmetric and momentum is conserved.  This is
   checked by the change of the total momentum over ten steps, which stays at round-off.  The
   second material is far from equilibrium in this case, so the check is made under large
   accelerations.

What it does not establish: anything about whether a given R is right for a given problem.  The
pairs that are cut carry real pressure for as long as the expanded particle has any, so a value
of R below the volume contrast of intact contact would remove physical forces.
"""
import dataclasses
import os
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
import testkit_ops as ops  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

DX0 = 0.02
NCELL = (12, 8, 8)
RHO0 = 1000.0


def _block(vol_factor, ratio, velocities=None):
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=tuple(n * DX0 for n in NCELL), dx0=DX0,
                         dim_mode=0, density0=RHO0, E=1.0e7, nu=0.3, kernel_correction=False)
    second = sd.positions[:, 0] > 0.5 * NCELL[0] * DX0
    sd.materials = [sd.materials[0], dataclasses.replace(sd.materials[0], name="b", mat_id=1)]
    sd.mat_ids = np.where(second, 1, 0).astype(np.int32)
    sd.object_ids = sd.mat_ids.copy()
    sd.volumes = np.where(second, vol_factor, 1.0).astype(np.float32) * sd.volumes
    sd.masses = (sd.volumes * RHO0).astype(np.float32)
    sd.contact_max_volume_ratio = ratio
    if velocities is not None:
        sd.velocities = velocities(sd.num_particles)
    return WarpSPHSolver(sd)


def _listed(s, cutoff):
    nst, j, c = ops.build_neighbours(s)
    x = s.x.numpy().astype(np.float64)
    i_idx = np.repeat(np.arange(len(x)), np.diff(nst[:len(x) + 1]))
    d = np.linalg.norm(x[i_idx] - x[j], axis=1)
    sel = d < cutoff
    return x, set(zip(i_idx[sel].tolist(), j[sel].tolist()))


class TestVolumeRatioCut(unittest.TestCase):

    def test_list_against_brute_force(self):
        res = {}
        for ratio in (50.0, 0.0):
            s = _block(100.0, ratio)
            x, listed = _listed(s, 0.9 * s.h)
            mat = s.mat_ids.numpy()
            tree = cKDTree(x)
            brute = {(i, jj) for i, nb in enumerate(tree.query_ball_point(x, 0.9 * s.h))
                     for jj in nb if jj != i}
            same = {(i, jj) for i, jj in brute if mat[i] == mat[jj]}
            cross = [(i, jj) for i, jj in listed if mat[i] != mat[jj]]
            res[ratio] = (listed, brute, same, cross)
            print(f"\nR = {ratio:g}, volume ratio 100: listed {len(listed)}, brute force "
                  f"{len(brute)}, of which within one material {len(same)}; listed across "
                  f"materials {len(cross)}")
        listed, brute, same, cross = res[50.0]
        self.assertEqual(listed, same)
        self.assertEqual(len(cross), 0)
        listed0, brute0, same0, cross0 = res[0.0]
        self.assertEqual(listed0, brute0)            # the control holds every pair
        self.assertGreater(len(cross0), 1000)        # among them the pairs across the materials

    def test_no_effect_below_the_ratio(self):
        out = []
        for ratio in (50.0, 0.0):
            rng = np.random.default_rng(5)
            s = _block(2.0, ratio, velocities=lambda n: rng.normal(0.0, 1.0, (n, 3)).astype(np.float32))
            for _ in range(10):
                s.step()
            out.append([s.x.numpy(), s.v.numpy(), s.V.numpy()])
        same = all(np.array_equal(a, b) for a, b in zip(*out))
        print(f"\nvolume ratio 2, R = 50 against no key, 10 steps: bit-identical {same}")
        self.assertTrue(same)

    def test_momentum_with_the_cut(self):
        rng = np.random.default_rng(7)
        s = _block(100.0, 50.0, velocities=lambda n: rng.normal(0.0, 1.0, (n, 3)).astype(np.float32))
        m = s.m.numpy().astype(np.float64)

        def mom():
            v = s.v.numpy().astype(np.float64)
            return (m[:, None] * v).sum(axis=0), (m * np.linalg.norm(v, axis=1)).sum()
        p0, _ = mom()
        for _ in range(10):
            s.step()
        p1, gross = mom()
        rel = np.abs(p1 - p0).max() / gross
        print(f"\nvolume ratio 100, R = 50, 10 steps: change of momentum / gross momentum {rel:.1e}")
        self.assertLess(rel, 1.0e-6)


if __name__ == "__main__":
    unittest.main()
