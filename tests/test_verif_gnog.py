# -*- coding: utf-8 -*-
"""
Verification of the penalty of Hourglass.form "gnogA" (Zhang et al. 2026, J. Comput. Phys. 550, 114646,
SPH-GNOG-A; CODE_DESCRIPTION 6.9; plans/PLAN_rpic_vs_full_2026-10-29.md, step 4).

The penalty acceleration ahat_i is accumulated over the steps from the increment
da_i = xi_G G (dt / rho_i) Sum_j (vh_ij . e_ij) / r_ij V_j grad_i W_ij, with vh_ij = v_ij -
(grad v_i + grad v_j) r_ij / 2 the part of the relative velocity that the velocity gradients do not
predict, and the stored value is rotated each step by the average Rodrigues rotation of all particles.
The cases are lattice blocks of one material, with h = 2 dx0, in plane strain and in 3D, with the full
correction, so that the velocity gradient is exact for a linear field wherever no direction of the inverse
is regularised; at h = 2 dx0 the smallest eigenvalue of the moment matrix of the lattice is 0.25, at the
corner, so that no direction is regularised at the default tolerance.

Checked:
1. A rigid rotation gives no penalty: after one step from a rigid rotation, max |da| is below 1e-4 of the
   increment that the same velocity amplitude gives in the hourglass mode of check 2.
2. A checkerboard velocity (the hourglass mode of a lattice, which the velocity gradient does not see) gives
   an increment that opposes it: Sum m da . v < 0.
3. The penalty conserves linear momentum: |Sum m da| is below 1e-5 of Sum m |da| in check 2.
4. The average rotation of a body in rigid rotation is the rotation of the step: R is R(omega dt) to 1e-6.
5. The refusals: a damper amplitude with "gnogA", axisymmetry, a symmetry plane, and an unknown form.
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.solver import DeckRefusedError  # noqa: E402
import testkit  # noqa: E402

wp.init()
DX0 = 0.01
OMEGA = 50.0


def _solver(dim_mode, **kw):
    size = (0.1, 0.1, 0.01) if dim_mode == 1 else (0.07, 0.07, 0.07)
    sd = testkit.make_scene_data(lower=(0.3, 0.2, 0.1), size=size, dx0=DX0, dim_mode=dim_mode)
    sd.kernel_correction = "full"
    sd.h = 2.0 * DX0
    sd.support_radius_factor = 4.0
    sd.hourglass_form = "gnogA"
    sd.hourglass_alpha = 0.0
    for k, v in kw.items():
        setattr(sd, k, v)
    return WarpSPHSolver(sd, device="cuda:0")


def _step(s, v):
    """One step from velocity v; returns (da, Rbar, dt)."""
    s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)
    s.step()
    return s.gnog_da.numpy().astype(np.float64), s.gnog_rbar.numpy()[0].astype(np.float64), float(s.dt)


def _rigid(s):
    x = s.x.numpy().astype(np.float64)
    c = x.mean(0)
    v = np.zeros_like(x)
    v[:, 0] = -OMEGA * (x[:, 1] - c[1])
    v[:, 1] = OMEGA * (x[:, 0] - c[0])
    return v


def _checker(s):
    x = s.x.numpy().astype(np.float64)
    k = np.rint(x / DX0).astype(int)
    sgn = (-1.0) ** (k[:, 0] + k[:, 1] + (k[:, 2] if s.dim_mode == 0 else 0))
    v = np.zeros_like(x)
    v[:, 0] = sgn * OMEGA * 0.05
    return v


class TestGnog(unittest.TestCase):
    def test_rigid_rotation_and_hourglass_mode(self):
        for dim_mode in (1, 0):
            with self.subTest(dim_mode=dim_mode):
                s = _solver(dim_mode)
                da_r, Rbar, dt = _step(s, _rigid(s))
                s2 = _solver(dim_mode)
                v_c = _checker(s2)
                da_c, _, _ = _step(s2, v_c)
                m = s2.m.numpy().astype(np.float64)
                scale = np.abs(da_c).max()
                # 1. no penalty for a rigid rotation
                self.assertLess(np.abs(da_r).max(), 1.0e-4 * scale)
                # 2. it opposes the hourglass mode
                self.assertLess((m[:, None] * da_c * v_c).sum(), 0.0)
                # 3. linear momentum
                self.assertLess(np.linalg.norm((m[:, None] * da_c).sum(0)),
                                1.0e-5 * (m * np.linalg.norm(da_c, axis=1)).sum())
                # 4. the average rotation is that of the step
                th = OMEGA * dt
                R = np.eye(3)
                R[0, 0] = R[1, 1] = np.cos(th)
                R[1, 0], R[0, 1] = np.sin(th), -np.sin(th)
                self.assertLess(np.abs(Rbar - R).max(), 1.0e-6)
                print(f"dim_mode {dim_mode}: max|da| rigid {np.abs(da_r).max():.3e}, hourglass mode "
                      f"{scale:.3e}; Sum m da.v {(m[:, None] * da_c * v_c).sum():.3e}; "
                      f"|Rbar - R| {np.abs(Rbar - R).max():.2e}")


class TestGnogRefusals(unittest.TestCase):
    def test_refusals(self):
        with self.assertRaises(DeckRefusedError):
            _solver(1, hourglass_alpha=0.1)
        with self.assertRaises(DeckRefusedError):
            _solver(2)
        with self.assertRaises(DeckRefusedError):
            _solver(1, sym_y=True)
        with self.assertRaises(DeckRefusedError):
            _solver(1, hourglass_form="viscous")


if __name__ == "__main__":
    unittest.main()
