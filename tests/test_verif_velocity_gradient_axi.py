# -*- coding: utf-8 -*-
"""
Verification: the velocity gradient of an axisymmetric deck, with and without the kernel
correction, in the interior, at the axis, and at free surfaces.

The question.  `test_verif_velocity_gradient` verifies the corrected velocity gradient in plane
strain only, and only in the interior.  The bullet decks are axisymmetric, and the switch
`Solver.kernelCorrection` changed their nose disc considerably (OPEN_POINTS.md A4 in the
manuscript repository, runs of 2026-10-11): with the correction, the cap of the Fig. 12 bullet
fails from the first microseconds.  Whether that is the more accurate answer or an artefact of
the corrected axisymmetric path depends on what the operator does where the bullet's jacket is:
within h of a free surface, and near the axis with its mirror images.

The operator.  In the meridional plane (x axial, y = r radial) the solid step forms
G_i = Sum_j w_j (v_j - v_i) (x) grad W_ij, with w_j the meridional quadrature weight and the
neighbours across r = 0 taken as mirror images (v_r negated), and with the correction multiplies
the 2x2 meridional block by the regularised inverse of E_i = Sum_j w_j (x_j - x_i) (x) grad W_ij
(eigenvalue tolerance `solver.corr_tol`).  The hoop component is G_tt = v_r / r, set exactly.

The instrument.  A block of the lattice from r = dx0/2, h = 3 dx0, built once with the correction
and once without, on the specialised solid step.  A velocity field is set, and one launch of the
fused velocity-gradient pass (`testkit_ops.lam_and_L`, the kernel the step uses) gives G with no
other operator touching the state.  The error is the largest deviation of a meridional component
from the prescribed value, relative to the largest prescribed component, in five regions: the
interior (more than h from every boundary), the axis rows (r < h), the outer surface (the outermost
row), the end face (the row at x = 0), and the corner where the two meet.  Three fields are used.

1. A general affine field, v_x = a x + b r, v_r = c x + d r, in every region except the axis rows:
   a field with v_r != 0 on the axis or v_x odd in r is not an axisymmetric field, and the mirror
   images (rightly) do not reproduce it there.
2. The axis-compatible affine field, v_x = a x, v_r = d r, in every region including the axis rows.
3. A meridional rotation about a point inside the block, v_x = -w (r - r0), v_r = w (x - x0),
   whose meridional strain rate is zero.  In three dimensions this is a rotation of each meridional
   section about a hoop line, which is not rigid (it stretches the hoop), but its meridional part is
   the planar rigid rotation that the plane-strain test uses, and the spurious meridional strain rate
   it produces at a free surface is what an everting jacket or a folding petal sees.

What it shows (GPU host, 2026-10-11, dx0 = 0.01, 40 x 20 lattice, corr_tol 0.1).  The corrected
axisymmetric gradient is exact to round-off (relative error 1e-6 or less) in every region, the
outer surface (lambda = 0.50), the end face and the corner (lambda = 0.25) included, and the axis
rows with the axis-compatible field; G_tt = v_r / r to round-off with either switch.  The
uncorrected gradient is accurate to 1 - lambda = 0.0026 in the interior and at the axis (the mirror
images make the axis an interior), but at a free surface it returns about lambda times the true
gradient: relative errors of 0.50 on the outer surface, 0.33 to 0.50 on the end face and 0.63 to
0.66 at the corner.  Under the meridional rotation it produces a spurious meridional strain rate
of 0.12 w on every free surface, where the corrected gradient gives none.  In a jacket wall of
about 15 particles, the three outermost rows on each side lie within h of a surface, so the
uncorrected gradient underestimates the strain rate over a large share of the wall; this is a
property of the operator, not a defect of the corrected path.  On this lattice the smallest
lambda (0.25) is above corr_tol, so the regularisation of the inverse is never active; for a
particle with fewer neighbours (a fragment, a corner of a crack) it is, and that case is not
tested here.

What it does not establish:
anything for a disordered lattice, a deformed body or a material interface (the contact plane of
the bullets and the jacket-core interface are interfaces, not free surfaces, in a welded deck), or
the effect of the correction on a whole step (stress update, bulk viscosity and the hourglass damper
all read G).
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
import testkit_ops as ops  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

DX0 = 0.01
LENGTH = 0.4
RADIUS = 0.2


def _solver(kernel_correction):
    sd = make_scene_data(lower=(0.0, DX0 / 2.0, 0.0), size=(LENGTH, RADIUS, 0.5 * DX0),
                         dx0=DX0, dim_mode=2, density0=1000.0, E=1.0e7, nu=0.3,
                         kernel_correction=kernel_correction)
    s = WarpSPHSolver(sd)
    assert s.dim_mode == 2
    assert bool(s.kernel_correction) == kernel_correction
    return s


def _grad(s, v):
    s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)
    ops.build_neighbours(s)
    ops.lam_and_L(s)
    return s.grad_v.numpy().astype(np.float64)


def _regions(x, h):
    xs, rs = x[:, 0], x[:, 1]
    x_max, r_max = xs.max(), rs.max()
    tol = 1e-6
    away_x = (xs > h) & (xs < x_max - h)
    away_r = (rs > h) & (rs < r_max - h)
    return {
        "interior": away_x & away_r,
        "axis rows": away_x & (rs < h),
        "outer surface": away_x & (np.abs(rs - r_max) < tol),
        "end face": away_r & (np.abs(xs - xs.min()) < tol),
        "corner": (np.abs(xs - xs.min()) < tol) & (np.abs(rs - r_max) < tol),
    }


def _merid_err(G, M):
    """Largest deviation of the 2x2 meridional block from M, relative to max |M|."""
    return np.abs(G[:, :2, :2] - M[None, :, :]).max(axis=(1, 2)) / np.abs(M).max()


class TestVelocityGradientAxi(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.solvers = {kc: _solver(kc) for kc in (True, False)}
        s = cls.solvers[True]
        cls.x = s.x.numpy().astype(np.float64)
        cls.h = float(s.h)
        cls.reg = _regions(cls.x, cls.h)
        ops.build_neighbours(s)
        cls.lam = ops.lam_and_L(s)

    def _table(self, title, errs):
        print(f"\n{title}: largest relative error of the meridional block")
        print(f"{'region':<16}{'particles':>10}{'lambda min':>12}{'corrected':>12}{'uncorrected':>13}")
        for name, mk in self.reg.items():
            print(f"{name:<16}{mk.sum():>10d}{self.lam[mk].min():>12.3f}"
                  f"{errs[True][mk].max() if mk.any() else np.nan:>12.2e}"
                  f"{errs[False][mk].max() if mk.any() else np.nan:>13.2e}")

    def test_general_affine_field(self):
        a, b, c, d = 1.4, -0.8, 0.5, 2.1
        M = np.array([[a, b], [c, d]])
        x, r = self.x[:, 0], self.x[:, 1]
        v = np.stack([a * x + b * r, c * x + d * r, np.zeros_like(x)], axis=1)
        errs, hoop = {}, {}
        for kc, s in self.solvers.items():
            G = _grad(s, v)
            errs[kc] = _merid_err(G, M)
            hoop[kc] = np.abs(G[:, 2, 2] - v[:, 1] / r).max()
        self._table("general affine field (axis rows not meaningful for this field)", errs)
        reg = self.reg
        # the hoop component is v_r / r, exactly, with either switch
        self.assertLess(max(hoop.values()), 1e-4 * np.abs(v[:, 1] / r).max())
        # the interior: exact with the correction, within 1 - lambda without it
        self.assertLess(errs[True][reg["interior"]].max(), 1e-3)
        self.assertLess(errs[False][reg["interior"]].max(), 1e-2)
        # free surfaces: exact with the correction; without it about lambda times the gradient,
        # which the measurement must see (the control)
        for name in ("outer surface", "end face", "corner"):
            self.assertLess(errs[True][reg[name]].max(), 1e-4, name)
            self.assertGreater(errs[False][reg[name]].max(), 0.2, name)

    def test_axis_compatible_field(self):
        a, d = 1.4, 2.1
        M = np.array([[a, 0.0], [0.0, d]])
        x, r = self.x[:, 0], self.x[:, 1]
        v = np.stack([a * x, d * r, np.zeros_like(x)], axis=1)
        errs = {}
        for kc, s in self.solvers.items():
            G = _grad(s, v)
            errs[kc] = _merid_err(G, M)
            self.assertLess(np.abs(G[:, 2, 2] - d).max(), 1e-4 * d)
        self._table("axis-compatible affine field (v_x = a x, v_r = d r)", errs)
        reg = self.reg
        # the axis rows are interior: the mirror images complete their neighbourhood
        for kc in (True, False):
            self.assertLess(errs[kc][reg["axis rows"]].max(),
                            max(2.0 * errs[kc][reg["interior"]].max(), 1e-3))

    def test_meridional_rotation(self):
        w = 5.0
        x0, r0 = 0.5 * LENGTH, 0.5 * RADIUS
        M = np.array([[0.0, -w], [w, 0.0]])
        x, r = self.x[:, 0], self.x[:, 1]
        v = np.stack([-w * (r - r0), w * (x - x0), np.zeros_like(x)], axis=1)
        errs, strain = {}, {}
        for kc, s in self.solvers.items():
            G = _grad(s, v)
            errs[kc] = _merid_err(G, M)
            Gm = G[:, :2, :2]
            D = 0.5 * (Gm + np.transpose(Gm, (0, 2, 1)))
            strain[kc] = np.abs(D).max(axis=(1, 2)) / w
        self._table("meridional rotation (error of G; the spurious strain rate is listed below)",
                    errs)
        print(f"{'region':<16}{'|D|/w corr.':>14}{'|D|/w uncorr.':>15}")
        for name, mk in self.reg.items():
            if name == "axis rows":
                continue
            print(f"{name:<16}{strain[True][mk].max():>14.2e}{strain[False][mk].max():>15.2e}")
        reg = self.reg
        self.assertLess(strain[True][reg["interior"]].max(), 1e-3)
        # no spurious strain rate at a free surface with the correction; without it one of order
        # 0.1 w, which the measurement must see (the control)
        for name in ("outer surface", "end face", "corner"):
            self.assertLess(strain[True][reg[name]].max(), 1e-4, name)
            self.assertGreater(strain[False][reg[name]].max(), 0.05, name)


if __name__ == "__main__":
    unittest.main()
