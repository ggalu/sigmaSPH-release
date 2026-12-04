# -*- coding: utf-8 -*-
"""
Verification Test 6: Velocity Gradient Reconstruction and Kinematic Decomposition.

Mathematical principle:
In continuum mechanics, the spatial velocity gradient tensor L = grad(v) decomposes
uniquely into:
1. Symmetric rate of deformation (strain rate):
   D = 0.5 * (grad(v) + grad(v)^T)
2. Skew-symmetric spin tensor (vorticity):
   Omega = 0.5 * (grad(v) - grad(v)^T)
3. Volumetric expansion rate (divergence):
   div(v) = tr(grad(v)) = tr(D)

In SPH with kernel correction matrix L_corr:
   grad(v)_i = - Sum_j V_j * (v_j - v_i) (x) L_corr_i * grad(W_ij)

This test verifies:
1. Exact reconstruction of an arbitrary affine velocity field v(x) = M * x in the interior.
2. For pure rigid rotation v = omega x x:
   - Strain rate vanishes identically: ||D||_inf < 1e-4.
   - Vorticity Omega matches the prescribed rotation vector omega_z to high precision.
3. Volumetric divergence tr(grad(v)) matches tr(M).
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, interior_mask


class TestVelocityGradient(unittest.TestCase):
    def test_affine_field_reconstruction(self):
        """Verify accurate reconstruction of arbitrary 2D velocity gradient M."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)
        h = 3.0 * dx0

        solver = make_solver(lower=lower, size=size, dx0=dx0, dim_mode=1, kernel_correction=True)
        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)

        # Prescribe non-symmetric affine gradient matrix M:
        # [dv_x/dx, dv_x/dy] = [ 1.4, -0.8]
        # [dv_y/dx, dv_y/dy] = [ 0.5,  2.1]
        M = np.array([[1.4, -0.8, 0.0],
                      [0.5,  2.1, 0.0],
                      [0.0,  0.0, 0.0]], dtype=np.float32)

        v_np = (pos @ M.T).astype(np.float32)
        solver.v = wp.from_numpy(v_np, dtype=wp.vec3, device="cuda:0")

        solver.step()
        grad_v = solver.grad_v.numpy()[int_mask]

        err_xx = np.max(np.abs(grad_v[:, 0, 0] - M[0, 0]))
        err_xy = np.max(np.abs(grad_v[:, 0, 1] - M[0, 1]))
        err_yx = np.max(np.abs(grad_v[:, 1, 0] - M[1, 0]))
        err_yy = np.max(np.abs(grad_v[:, 1, 1] - M[1, 1]))

        max_err = max(err_xx, err_xy, err_yx, err_yy)
        self.assertLess(
            max_err, 0.05,
            f"Affine gradient reconstruction error {max_err:.4e} exceeds 0.05"
        )

        # Divergence check: div(v) = tr(grad(v)) = M_xx + M_yy
        expected_div = M[0, 0] + M[1, 1]
        div_v = grad_v[:, 0, 0] + grad_v[:, 1, 1]
        mean_div = np.mean(div_v)
        rel_div_err = abs(mean_div - expected_div) / abs(expected_div)
        self.assertLess(
            rel_div_err, 0.02,
            f"Divergence error {rel_div_err:.4e} exceeds 2% (measured: {mean_div:.4f}, expected: {expected_div:.4f})"
        )

    def test_rigid_rotation_pure_vorticity(self):
        """Verify that pure rigid rotation yields zero strain rate D=0 and exact spin Omega."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)
        h = 3.0 * dx0

        solver = make_solver(lower=lower, size=size, dx0=dx0, dim_mode=1, kernel_correction=True)
        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)

        omega_z = 5.0  # rad/s
        v_np = np.zeros_like(pos)
        v_np[:, 0] = -omega_z * pos[:, 1]
        v_np[:, 1] = +omega_z * pos[:, 0]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        solver.step()
        grad_v = solver.grad_v.numpy()[int_mask]

        # Symmetrize and anti-symmetrize
        D_xx = grad_v[:, 0, 0]
        D_yy = grad_v[:, 1, 1]
        D_xy = 0.5 * (grad_v[:, 0, 1] + grad_v[:, 1, 0])
        Omega_xy = 0.5 * (grad_v[:, 0, 1] - grad_v[:, 1, 0])

        max_D = max(np.max(np.abs(D_xx)), np.max(np.abs(D_yy)), np.max(np.abs(D_xy)))
        self.assertLess(
            max_D, 0.05,
            f"Spurious rate of deformation under pure rotation {max_D:.4e} exceeds 0.05 (expected ~0)"
        )

        # Omega_xy should be -omega_z
        mean_omega = np.mean(Omega_xy)
        rel_omega_err = abs(mean_omega - (-omega_z)) / omega_z
        self.assertLess(
            rel_omega_err, 0.02,
            f"Spin tensor error {rel_omega_err:.4e} exceeds 2% (measured: {mean_omega:.4f}, expected: {-omega_z:.4f})"
        )

    def test_rigid_rotation_rpic_free_surface_strain_free(self):
        """Verify that RPIC maintains zero strain rate everywhere including the free surface."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)
        h = 3.0 * dx0

        solver = make_solver(lower=lower, size=size, dx0=dx0, dim_mode=1, kernel_correction="rpic")
        pos = solver.dump()["position"]

        omega_z = 5.0  # rad/s
        v_np = np.zeros_like(pos)
        v_np[:, 0] = -omega_z * pos[:, 1]
        v_np[:, 1] = +omega_z * pos[:, 0]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        solver.step()
        grad_v = solver.grad_v.numpy()

        # Check ALL particles, including free surfaces and corners
        D_xx = grad_v[:, 0, 0]
        D_yy = grad_v[:, 1, 1]
        D_xy = 0.5 * (grad_v[:, 0, 1] + grad_v[:, 1, 0])
        Omega_xy = 0.5 * (grad_v[:, 0, 1] - grad_v[:, 1, 0])

        max_D_all = max(np.max(np.abs(D_xx)), np.max(np.abs(D_yy)), np.max(np.abs(D_xy)))
        self.assertLess(
            max_D_all, 1.0e-4,
            f"Spurious rate of deformation under pure rotation with RPIC {max_D_all:.4e} exceeds 1e-4"
        )

        # Omega_xy must be exactly -omega_z everywhere
        max_omega_err = np.max(np.abs(Omega_xy - (-omega_z)))
        self.assertLess(
            max_omega_err, 1.0e-3,
            f"Spin tensor error with RPIC {max_omega_err:.4e} exceeds 1e-3 across entire domain"
        )


if __name__ == "__main__":
    unittest.main()
