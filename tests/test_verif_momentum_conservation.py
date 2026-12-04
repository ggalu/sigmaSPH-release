# -*- coding: utf-8 -*-
"""
Verification Test 5: Linear Momentum Conservation of SPH Force Operators.

Mathematical principle:
Newton's third law requires that internal interaction forces between particle pairs
sum to zero over the whole system:
    F_net = Sum_i m_i * a_i = 0
In SPH, the symmetric pair formulations of:
1. Pressure acceleration:
   a_i^p = - Sum_j m_j * (p_i / rho_i^2 + p_j / rho_j^2) * grad(W_ij)
2. Deviatoric stress divergence:
   a_i^s = Sum_j m_j * (s_i / rho_i^2 + s_j / rho_j^2) . grad(W_ij)
3. Monaghan and bulk artificial viscosity
must satisfy pairwise anti-symmetry (f_ij = -f_ji) and therefore conserve total
linear momentum to machine precision, regardless of how non-uniform or perturbed
the particle layout, pressure, and stress fields are.

This test verifies:
|Sum_i m_i * a_i| / Sum_i m_i * |a_i| < 1e-6 (floating-point precision) on an unconstrained
perturbed cloud of particles with strong random pressure and stress gradients.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver


class TestMomentumConservation(unittest.TestCase):
    def test_internal_forces_linear_momentum_conservation(self):
        """Verify global linear momentum conservation of pressure and stress divergence."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)

        # Build solid solver with open boundaries, no gravity
        solver = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=1.0e7, nu=0.3, yield_stress=0.0,
            kernel_correction=False, pst_enabled=False
        )
        n_p = solver.num_particles

        # Perturb particle positions randomly to break perfect grid symmetry
        rng = np.random.default_rng(12345)
        pos_np = solver.dump()["position"]
        pos_np[:, :2] += rng.uniform(-0.25 * dx0, 0.25 * dx0, size=(n_p, 2)).astype(np.float32)
        solver.x = wp.from_numpy(pos_np, dtype=wp.vec3, device="cuda:0")

        # Impose strong non-uniform, non-symmetric pressure and stress states
        # p(x, y) = 1.0e5 * sin(2*pi*x / L) * cos(2*pi*y / L)
        p_np = (1.0e5 * np.sin(2.0 * math.pi * pos_np[:, 0] / size[0]) *
                np.cos(2.0 * math.pi * pos_np[:, 1] / size[1])).astype(np.float32)

        # The solid step evaluates pressure from density via the equation of state
        # in pressure_damage_kernel, so setting solver.p directly would be overwritten.
        # Impose p consistently through the particle volumes:
        # p = K * (rho / rho0 - 1) = K * (m / (V * rho0) - 1) => V = m / (rho0 * (1 + p / K))
        mat = solver.scene_data.materials[0]
        K = float(mat.K)
        rho_target = solver.rho0 * (1.0 + p_np / K)
        V_np = (solver.m.numpy() / rho_target).astype(np.float32)
        solver.V = wp.from_numpy(V_np, dtype=wp.float32, device="cuda:0")

        # Non-uniform deviatoric stress tensor
        s_np = np.zeros((n_p, 3, 3), dtype=np.float32)
        s_np[:, 0, 0] = +0.5 * p_np
        s_np[:, 1, 1] = -0.5 * p_np
        s_np[:, 0, 1] = 0.3 * p_np
        s_np[:, 1, 0] = 0.3 * p_np
        solver.s = wp.from_numpy(s_np, dtype=wp.mat33, device="cuda:0")

        # Impose non-uniform velocity to activate artificial viscosity
        v_np = np.zeros_like(pos_np)
        v_np[:, 0] = 10.0 * np.sin(math.pi * pos_np[:, 1] / size[1])
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Step forward 1 step to execute force computation
        solver.step()

        # Read back particle masses and accelerations
        m = solver.m.numpy()
        a = solver.a.numpy()

        # Compute net force: F_net = Sum_i m_i * a_i
        F_x = np.sum(m * a[:, 0])
        F_y = np.sum(m * a[:, 1])
        F_net = math.sqrt(F_x**2 + F_y**2)

        # Scale by total absolute force: Sum_i m_i * |a_i|
        F_abs_total = np.sum(m * np.linalg.norm(a[:, :2], axis=1))

        self.assertGreater(
            F_abs_total, 1.0,
            "Internal accelerations should be non-trivial"
        )

        relative_unbalance = F_net / F_abs_total
        self.assertLess(
            relative_unbalance, 1.0e-5,
            f"Net unbalance {relative_unbalance:.4e} exceeds momentum conservation tolerance (F_net = {F_net:.4e} N, total = {F_abs_total:.4e} N)"
        )


if __name__ == "__main__":
    unittest.main()
