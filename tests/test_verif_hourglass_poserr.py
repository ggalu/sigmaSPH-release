# -*- coding: utf-8 -*-
"""
Verification Test: the viscous position-error hourglass control (Hourglass.form "mm_viscous" and
"epj_viscous", src/warp_sph/hg_poserr.py), ported from the Taichi solver for the comparison study
C2 of the hourglass article (CMAME revision, 2026-12).

Principle:
The control measures the position error eps_ij = (F_i + F_j)/2 X_ij - x_ij of a pair against a
stored reference X, with F_i = E_i G_i^-1 formed on the current neighbours. For x = A X + b, both
sums carry the same weights, so G_i = A^-1 E_i and F_i = A exactly, free surfaces included, and
eps_ij = 0: an affine deformation of the reference produces no force. The pair force
k_ij (v_ij . x_ij) grad_i W_ij is antisymmetric, so the momentum is conserved. The gate passes a
pair only when (v_ij . x_ij)(eps_ij . x_ij) < 0 (strict, "mm_viscous").

The case: a plane-strain block of 40 x 20 particles (dx0 = 0.005 m), one solver step (neighbour
list), with the reference X set to the current lattice.

This test verifies:
1. For x = A X with a shear and stretch A, F_i = A to float32 rounding at every particle, and the
   acceleration vanishes for random velocities (eps = 0, so k = 0).
2. For a random displacement of x against X and random velocities, sum_i m_i a_i = 0 to
   round-off.
3. The gate acts: reversing v reverses the sign of v_ij . x_ij and so changes the set of active
   pairs, so a(-v) differs from -a(v). An ungated viscosity would be odd in v, a(-v) = -a(v).
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.hg_poserr import pe_accel_kernel, pe_F_kernel  # noqa: E402
from warp_sph.hg_rayleigh import rl_group_kernel  # noqa: E402


class TestHourglassPositionError(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        wp.init()
        dx0 = 0.005
        sd = make_scene_data(size=(0.2, 0.1, 0.5 * dx0), dx0=dx0, dim_mode=1,
                             kernel_correction=False, hourglass_alpha=10.0)
        sd.hourglass_form = "mm_viscous"
        sd.hg_sts_mode = "subcycle"
        cls.s = WarpSPHSolver(sd, device="cuda:0" if wp.is_cuda_available() else "cpu")
        cls.s.step()
        cls.X = cls.s.x.numpy().copy()
        cls.rng = np.random.default_rng(3)

    def _eval(self, x_np, v_np):
        s = self.s
        N, dev = s.num_particles, s.device
        s.x.assign(x_np.astype(np.float32))
        X = wp.array(self.X.astype(np.float32), dtype=wp.vec3, device=dev)
        grp = wp.zeros(N, dtype=int, device=dev)
        wp.launch(rl_group_kernel, dim=N, device=dev, inputs=[s.mat_ids, s.body_id, 0, 1, grp])
        F = wp.zeros(N, dtype=wp.mat33, device=dev)
        wp.launch(pe_F_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, X, s.V, grp, s.h, s.dim_mode, s.mmask,
                          s.axi_r_min, F])
        a = wp.zeros(N, dtype=wp.vec3, device=dev)
        v = wp.array(v_np.astype(np.float32), dtype=wp.vec3, device=dev)
        wp.launch(pe_accel_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, X, F, v, s.V, s.m, s.damage, s.mat_ids, grp,
                          s.cm, s.msp, s.h, s.dim_mode, s.mmask, s.axi_r_min, s.dx0, 1, 0, 0, a])
        s.x.assign(self.X.astype(np.float32))
        return F.numpy().astype(np.float64), a.numpy().astype(np.float64)

    def _v(self):
        v = np.zeros_like(self.X)
        v[:, :2] = self.rng.normal(0.0, 1.0, size=(len(v), 2))
        return v

    def test_affine_reference(self):
        A = np.array([[1.03, 0.02, 0.0], [0.01, 0.98, 0.0], [0.0, 0.0, 1.0]])
        c = self.X.mean(0)
        x = (self.X - c) @ A.T + c
        F, a = self._eval(x, self._v())
        self.assertLess(np.abs(F[:, :2, :2] - A[:2, :2]).max(), 1e-4)
        _, a_ref = self._eval(x + self.rng.normal(0.0, 0.05 * self.s.dx0, size=x.shape) * [1, 1, 0],
                              self._v())
        self.assertLess(np.abs(a).max() / np.abs(a_ref).max(), 1e-3)

    def test_momentum(self):
        x = self.X + self.rng.normal(0.0, 0.05 * self.s.dx0, size=self.X.shape) * [1, 1, 0]
        _, a = self._eval(x, self._v())
        m = self.s.m.numpy().astype(np.float64)
        f = m[:, None] * a
        self.assertLess(np.abs(f.sum(0)).max() / np.abs(f).sum(), 1e-6)

    def test_gate(self):
        x = self.X + self.rng.normal(0.0, 0.05 * self.s.dx0, size=self.X.shape) * [1, 1, 0]
        v = self._v()
        _, ap = self._eval(x, v)
        _, am = self._eval(x, -v)
        self.assertGreater(np.abs(ap + am).max() / np.abs(ap).max(), 1e-2)


if __name__ == "__main__":
    unittest.main()
