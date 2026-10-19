# -*- coding: utf-8 -*-
"""
Verification: the axis of an axisymmetric deck is not a free surface, and what the
conservative radial force costs under uniform pressure.

The question.  An axisymmetric deck stores the meridional half-plane r >= 0 only.  A particle
within h of the axis is missing every neighbour on the far side, and left alone every sum
reads the axis as a free surface: lambda falls to the free-surface value, Sum_j w_j grad W_ij
stops vanishing, and a body under uniform pressure acquires a spurious force out of the axis
(CODE_DESCRIPTION §6.1, §6.12).  The solid step visits the mirror images of the neighbours
across y = 0 instead.  This module measures whether that makes the innermost row
indistinguishable from the interior.

The instrument.  A lattice laid from r = dx0/2, h = 3 dx0, run once as an axisymmetric deck and
once in plane strain, where the same row genuinely is a free surface.  On each, the solver's
own neighbour list and its fused lambda pass give lambda; h Sum_j w_j grad W_ij is summed in
float64 from the same list; and one launch of the solver's force kernel with a uniform pressure
p0 and zero deviator gives the spurious acceleration, normalised by p0 / (rho h).  The plane-
strain twin is the control: it shows the measurement can see a missing half-neighbourhood.

The conservative radial force (Domain.conservativeRadialForce) carries the pair radius in the
radial pair force and drops the explicit sigma_rr / r source, which the pair sum then has to
generate.  It generates (sigma K)_r / r instead, with K_b = Sum_j w_j (r_j - r_i) d_b W_ij the
first moment of the pair sum.  K_r is lambda = 0.9974 in the interior at h = 3 dx0, and about
0.74 on the first row of a face normal to the axis, so until 2026-10-18 a uniform stress left
a spurious radial acceleration of 0.0026 sigma_rr / (rho r) in the interior and 0.26
sigma_rr / (rho r) on such a face.  The force pass now accumulates K and adds the difference
to the explicit source (CODE_DESCRIPTION 6.12).  The module measures the radial acceleration
of both forms at two spacings, under uniform pressure and under sigma_rr = sigma_tt = -p0,
sigma_xx = 0, which is in equilibrium with traction-free end faces, in the interior and on the
first two rows of the end face.  The default form is the control: its source does not depend
on K.

The hoop stress power.  The internal energy rate must contain sigma_tt D_tt = sigma_tt v_r / r.
Under the conservative form it enters as -v . a_geom; under the default form it was missing
until 2026-10-18.  One launch of the force kernel with uniform pressure p0 and the uniform
radial expansion v_r = alpha r, for which sigma : D = -2 p0 alpha (half in-plane, half hoop),
measures rho de/dt in the interior with both forms.

What it does not establish: anything under a non-uniform stress, or once the lattice is
disordered; and the figures are for h = 3 dx0 only.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
import testkit_ops as ops  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

RHO0 = 1000.0
P0 = 1.0e5


def _solver(dx0, dim_mode, length=0.4, radius=0.2, conservative_r=False):
    sd = make_scene_data(lower=(0.0, dx0 / 2.0, 0.0), size=(length, radius, 0.5 * dx0),
                         dx0=dx0, dim_mode=dim_mode, density0=RHO0, E=1.0e7, nu=0.3,
                         kernel_correction=False)
    sd.axi_conservative_r = conservative_r
    s = WarpSPHSolver(sd)
    return s


def _measure(s, length):
    nst, j, c = ops.build_neighbours(s)
    lam = ops.lam_and_L(s)
    G = ops.kernel_grad_sum(s, nst, j, c)
    a = ops.pair_accel(s, np.full(s.num_particles, P0))
    x = s.x.numpy()
    away = (x[:, 0] > s.h) & (x[:, 0] < length - s.h)
    return x, lam, np.linalg.norm(G, axis=1), a, away


class TestAxisMirror(unittest.TestCase):

    def test_axis_is_not_a_free_surface(self):
        dx0, L = 0.01, 0.4
        rows = {}
        for dm in (2, 1):
            s = _solver(dx0, dm, L)
            x, lam, G, a, away = _measure(s, L)
            norm = P0 / (RHO0 * s.h)
            for name, r in (("innermost", 0.5 * dx0), ("interior", 10.5 * dx0)):
                mk = away & (np.abs(x[:, 1] - r) < 1e-6)
                rows[(dm, name)] = (lam[mk].mean(), G[mk].max(),
                                    np.linalg.norm(a[mk], axis=1).max() / norm)
        print("\nrow                     lambda   |h Sum w gradW|   |a| / (p/(rho h))")
        for (dm, name), (l, g, acc) in rows.items():
            label = ("axisymmetric " if dm == 2 else "plane strain ") + name
            print(f"{label:<24}{l:8.4f}   {g:12.2e}   {acc:14.2e}")
        l_ax, g_ax, a_ax = rows[(2, "innermost")]
        l_in, g_in, a_in = rows[(2, "interior")]
        l_ps, g_ps, a_ps = rows[(1, "innermost")]
        # the axis row is the interior to round-off
        self.assertLess(abs(l_ax - l_in), 1.0e-4)
        self.assertLess(g_ax, 1.0e-4)
        self.assertLess(a_ax, 1.0e-4)
        # the control: the same row in plane strain is a free surface, and the measurement sees it
        self.assertLess(l_ps, 0.6)
        self.assertGreater(g_ps, 0.5)
        self.assertGreater(a_ps, 0.5)

    def test_radial_forms_in_equilibrium(self):
        L, R = 0.4, 0.2
        print("\nuniform stress: |a_r| rho r / p0, median per row")
        for dx0 in (0.02, 0.01):
            for cr in (False, True):
                s = _solver(dx0, 2, L, R, conservative_r=cr)
                ops.build_neighbours(s)
                x = s.x.numpy()
                N = len(x)
                dev = np.zeros((N, 3, 3))
                dev[:, 0, 0], dev[:, 1, 1], dev[:, 2, 2] = 2 * P0 / 3, -P0 / 3, -P0 / 3
                states = {"uniform p": (np.full(N, P0), None),
                          "free ends": (np.full(N, 2 * P0 / 3), dev)}
                inner = (x[:, 1] > 0) & (x[:, 1] < R - s.h)
                rows = np.unique(np.round(x[:, 0], 6))
                for name, (p, sd) in states.items():
                    b = np.abs(ops.pair_accel(s, p, sd)[:, 1]) * RHO0 * x[:, 1] / P0
                    interior = inner & (x[:, 0] > s.h) & (x[:, 0] < L - s.h)
                    face = [np.median(b[inner & (np.abs(x[:, 0] - xr) < 1e-6)]) for xr in rows[:2]]
                    print(f"  dx0 = {dx0}, {'conservative' if cr else 'default':12s} {name:9s}: "
                          f"interior max {b[interior].max():.1e}, end-face rows "
                          f"{face[0]:.1e} {face[1]:.1e}")
                    # float32 round-off; the uncorrected conservative form gave 2.6e-3 and 0.26
                    self.assertLess(b[interior].max(), 1.0e-4)
                    self.assertLess(max(face), 1.0e-4)

    def test_hoop_stress_power(self):
        L, R, dx0, alpha = 0.4, 0.2, 0.01, 1.0
        print("\nuniform p0, v_r = alpha r: rho de/dt / (-2 p0 alpha), interior")
        for cr in (False, True):
            s = _solver(dx0, 2, L, R, conservative_r=cr)
            ops.build_neighbours(s)
            x = s.x.numpy()
            v = np.zeros_like(x)
            v[:, 1] = alpha * x[:, 1]
            s.v.assign(v)
            _, de = ops.pair_rates(s, np.full(len(x), P0))
            mk = (x[:, 0] > s.h) & (x[:, 0] < L - s.h) & (x[:, 1] < R - s.h)
            ratio = de[mk] * RHO0 / (-2.0 * P0 * alpha)
            print(f"  {'conservative' if cr else 'default':12s}: "
                  f"min {ratio.min():.4f}, max {ratio.max():.4f}")
            # the in-plane half comes from the pair sum with its lattice moment; without the
            # hoop power the ratio is 0.5
            self.assertLess(np.abs(ratio - 1.0).max(), 0.01)


if __name__ == "__main__":
    unittest.main()
