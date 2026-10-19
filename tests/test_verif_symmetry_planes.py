# -*- coding: utf-8 -*-
"""
Verification: Cartesian symmetry planes (Domain.symmetryPlanes "yz") on the solid step.

The question.  A quarter model stores y >= 0, z >= 0 and treats the planes y = 0 and z = 0 as
mirrors: every neighbour sum visits the images of the neighbours across each plane and the
corner image across both (image codes 1, 2, 3; CODE_DESCRIPTION §6.1, §6.13).  Four things are
asked of that, and this module measures each on a block laid from dx0/2 off both planes,
h = 3 dx0, 2880 particles:

1. Uniform-stress patch test.  One launch of the solver's force kernel with a uniform pressure
   p0 and zero deviator; the spurious acceleration normalised by p0 / (rho h), on the rows next
   to each plane, in the corner and in the interior.  The same lattice with the planes switched
   off is the control: without it, a quiet result could equally mean the solver had stopped
   mirroring.
2. Completeness of the neighbour list.  Every pair (i, j, image) the solver's list holds within
   0.9 h, against a brute-force enumeration over the stored particles and their three reflected
   copies.  Both a deficit (the plane is still open) and a surplus (an image visited twice) are
   failures.  0.9 h rather than h, because an undeformed lattice places whole shells of pairs at
   exactly r = h, where float32 and float64 break ties differently; those pairs carry no weight.
3. Quarter against full.  A full block whose rows fall where the quarter's rows and their images
   fall gives the same Shepard sum Sum_j W_ij V_j at every stored particle.
4. Axial momentum.  Over 30 steps of the quarter block from random velocities, Sum m v_x is
   conserved to round-off.  The image forces have no reaction inside the stored set, but their x
   components cancel by the symmetry.  The transverse momenta are not conserved, because the
   planes carry reactions; the module records how much p_y changes to show that it is not a
   conservation statement.

What it does not establish: anything on a disordered or deformed lattice, or about how a quarter
model filters the azimuthal modes of a fragmenting body (only m = 0, 4, 8, ... survive).
"""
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
NCELL = (20, 12, 12)
RHO0 = 1000.0
P0 = 1.0e5


def _quarter(planes=True, velocities=None):
    sd = make_scene_data(lower=(0.0, DX0 / 2, DX0 / 2),
                         size=tuple(n * DX0 for n in NCELL), dx0=DX0, dim_mode=0,
                         density0=RHO0, E=1.0e7, nu=0.3, kernel_correction=False)
    sd.sym_y = sd.sym_z = planes
    if velocities is not None:
        sd.velocities = velocities(sd.num_particles)
    s = WarpSPHSolver(sd)
    return s


def _pairs(s, nst, j, c, cutoff):
    x = s.x.numpy().astype(np.float64)
    N = len(x)
    i_idx = np.repeat(np.arange(N), np.diff(nst[:N + 1]))
    xr = x[j].copy()
    xr[:, 1] = np.where(c & 1, -xr[:, 1], xr[:, 1])
    xr[:, 2] = np.where(c & 2, -xr[:, 2], xr[:, 2])
    d = np.linalg.norm(x[i_idx] - xr, axis=1)
    return x, i_idx, d


def _shepard(s):
    nst, j, c = ops.build_neighbours(s)
    x, i_idx, d = _pairs(s, nst, j, c, s.h)
    V = s.V.numpy().astype(np.float64)
    h = s.h
    alpha = 21.0 / (2.0 * np.pi * h ** 3)
    q = d / h
    W = np.where(q < 1.0, alpha * (1.0 - q) ** 4 * (4.0 * q + 1.0), 0.0)
    out = np.zeros(len(x))
    np.add.at(out, i_idx, W * V[j])
    return x, out + alpha * V


class TestSymmetryPlanes(unittest.TestCase):

    def test_patch_test_with_control(self):
        size = [n * DX0 for n in NCELL]
        res = {}
        for planes in (True, False):
            s = _quarter(planes)
            ops.build_neighbours(s)
            ops.lam_and_L(s)
            x = s.x.numpy()
            h = s.h
            an = np.linalg.norm(ops.pair_accel(s, np.full(s.num_particles, P0)), axis=1) / (P0 / (RHO0 * h))
            xin = (x[:, 0] > h) & (x[:, 0] < size[0] - h)
            y0 = np.abs(x[:, 1] - DX0 / 2) < 1e-6
            z0 = np.abs(x[:, 2] - DX0 / 2) < 1e-6
            yin = (x[:, 1] > h) & (x[:, 1] < size[1] - h)
            zin = (x[:, 2] > h) & (x[:, 2] < size[2] - h)
            res[planes] = {"interior": an[xin & yin & zin].max(), "on the y plane": an[xin & y0 & zin].max(),
                           "on the z plane": an[xin & z0 & yin].max(), "corner": an[xin & y0 & z0].max()}
        print("\n|a| / (p/(rho h)) under uniform pressure     planes on    planes off")
        for k in res[True]:
            print(f"  {k:<40}{res[True][k]:10.2e}  {res[False][k]:10.2e}")
        for k in res[True]:
            self.assertLess(res[True][k], 1.0e-4)
        self.assertLess(res[False]["interior"], 1.0e-4)      # the selection is honest
        for k in ("on the y plane", "on the z plane", "corner"):
            self.assertGreater(res[False][k], 0.5)          # and the control sees the open plane

    def test_neighbour_list_complete(self):
        s = _quarter(True)
        nst, j, c = ops.build_neighbours(s)
        x, i_idx, d = _pairs(s, nst, j, c, s.h)
        sel = d < 0.9 * s.h
        listed = set(zip(i_idx[sel].tolist(), j[sel].tolist(), c[sel].tolist()))
        brute = set()
        for code in range(4):
            tree = cKDTree(ops.mirror(x, code))
            for i, nb in enumerate(tree.query_ball_point(x, 0.9 * s.h)):
                for jj in nb:
                    if code == 0 and jj == i:
                        continue
                    brute.add((i, jj, code))
        deficit, surplus = len(brute - listed), len(listed - brute)
        print(f"\npairs within 0.9 h: list {len(listed)}, brute force {len(brute)}, "
              f"deficit {deficit}, surplus {surplus}")
        self.assertEqual(deficit, 0)
        self.assertEqual(surplus, 0)

    def test_quarter_against_full(self):
        xq, sq = _shepard(_quarter(True))
        sdf = make_scene_data(lower=(0.0, -(NCELL[1] - 0.5) * DX0, -(NCELL[2] - 0.5) * DX0),
                              size=(NCELL[0] * DX0, 2 * NCELL[1] * DX0, 2 * NCELL[2] * DX0),
                              dx0=DX0, dim_mode=0, density0=RHO0, E=1.0e7, nu=0.3,
                              kernel_correction=False)
        xf, sf = _shepard(WarpSPHSolver(sdf))
        key = lambda x: [tuple(r) for r in np.round(x / DX0 * 2).astype(int)]
        full = dict(zip(key(xf), sf))
        rel = np.array([abs(sq[k] - full[t]) / full[t] for k, t in enumerate(key(xq))])
        print(f"\nShepard sum, quarter against full: max relative difference {rel.max():.1e} "
              f"over {len(xq)} particles")
        self.assertLess(rel.max(), 1.0e-10)

    def test_axial_momentum(self):
        rng = np.random.default_rng(3)
        s = _quarter(True, velocities=lambda n: rng.normal(0.0, 1.0, (n, 3)).astype(np.float32))
        m = s.m.numpy().astype(np.float64)

        def mom():
            v = s.v.numpy().astype(np.float64)
            return (m * v[:, 0]).sum(), (m * v[:, 1]).sum(), (m * np.linalg.norm(v, axis=1)).sum()
        px0, py0, _ = mom()
        for _ in range(30):
            s.step()
        px1, py1, gross = mom()
        print(f"\n30 steps: change of p_x / gross momentum {(px1 - px0) / gross:.1e}, "
              f"change of p_y / gross {(py1 - py0) / gross:.1e}")
        self.assertLess(abs(px1 - px0) / gross, 1.0e-6)
        self.assertGreater(abs(py1 - py0) / gross, 1.0e-3)


if __name__ == "__main__":
    unittest.main()
