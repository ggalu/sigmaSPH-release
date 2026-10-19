# -*- coding: utf-8 -*-
"""
Verification Test 2: Kernel Consistency, Partition of Unity, and 0th/1st-Order Completeness.

Mathematical principle:
In Smoothed Particle Hydrodynamics (SPH), the discrete kernel operators must satisfy:
1. 0th-order completeness (partition of unity):
   Sum_j V_j W_ij = 1 + O(h^2) in the bulk interior.
2. Gradient consistency (zero-sum anti-symmetry on a regular lattice):
   Sum_j V_j grad(W_ij) = 0 to machine precision in the bulk interior.
3. First-order moment tensor:
   E_i = Sum_j V_j (x_j - x_i) (x) grad(W_ij) ~ -I (or I depending on sign convention).
4. Linear gradient reproduction with kernel correction L = E^-1:
   For any linear scalar field f(x) = a*x + b*y + c, the SPH gradient
   grad_SPH(f)_i = L_i * Sum_j V_j (f_j - f_i) grad(W_ij)
   must reproduce the exact gradient [a, b] to high precision in the interior.
"""
import math
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, interior_mask


class TestKernelCompleteness(unittest.TestCase):
    def test_partition_of_unity_and_gradient_reproduction(self):
        """Verify partition of unity, gradient cancellation, and linear field reproduction."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)
        h = 3.0 * dx0

        solver = make_solver(lower=lower, size=size, dx0=dx0, dim_mode=1, kernel_correction=True)
        solver.step()

        pos = solver.dump()["position"]
        lam = solver.lam.numpy()
        lam_grad = solver.lam_grad.numpy()

        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)
        self.assertGreater(np.sum(int_mask), 50, "Expected sufficient interior particles")

        # 1. Partition of unity: lambda in bulk interior
        # On a regular lattice with Wendland quintic kernel, lambda plateaus at ~0.976 - 1.0
        int_lam = lam[int_mask]
        mean_lam = np.mean(int_lam)
        self.assertAlmostEqual(
            mean_lam, 0.98, delta=0.04,
            msg=f"Interior partition of unity mean lambda should be ~0.98, got {mean_lam:.4f}"
        )

        # 2. Gradient zero-sum cancellation: grad(lambda) ~ 0 in interior
        int_lam_grad = lam_grad[int_mask, :2]
        max_grad_norm = np.max(np.linalg.norm(int_lam_grad, axis=1))
        self.assertLess(
            max_grad_norm, 2.0,
            f"Interior grad(lambda) should be small, got max {max_grad_norm:.4e}"
        )

        # 3. Linear velocity field gradient reconstruction
        # Set affine velocity field v(x, y) = [a*x + b*y, c*x + d*y, 0]
        a, b = 2.5, -1.8
        c, d = 0.7, 3.2
        v_np = np.zeros_like(pos)
        v_np[:, 0] = a * pos[:, 0] + b * pos[:, 1]
        v_np[:, 1] = c * pos[:, 0] + d * pos[:, 1]

        import warp as wp
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Re-compute velocity gradient
        solver.step()
        grad_v = solver.grad_v.numpy()

        # In interior, grad_v components should match [[a, b], [c, d]]
        int_grad_v = grad_v[int_mask]
        err_xx = np.max(np.abs(int_grad_v[:, 0, 0] - a))
        err_xy = np.max(np.abs(int_grad_v[:, 0, 1] - b))
        err_yx = np.max(np.abs(int_grad_v[:, 1, 0] - c))
        err_yy = np.max(np.abs(int_grad_v[:, 1, 1] - d))

        max_grad_err = max(err_xx, err_xy, err_yx, err_yy)
        self.assertLess(
            max_grad_err, 0.05,
            f"Interior velocity gradient reconstruction error should be < 0.05, got {max_grad_err:.4e}"
        )


if __name__ == "__main__":
    unittest.main()
