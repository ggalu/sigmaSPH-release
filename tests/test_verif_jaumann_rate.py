# -*- coding: utf-8 -*-
"""
Verification Test 3: Jaumann Objective Stress Rate and Rigid-Body Frame Indifference.

Mathematical principle:
In continuum solid mechanics, the Cauchy stress tensor must be objective under rigid-body
rotations. The Jaumann rate advances deviatoric stress via:
    s_dot = 2 G dev(D) + Omega * s - s * Omega
where D = 0.5 * (grad(v) + grad(v)^T) is the symmetric rate of deformation and
Omega = 0.5 * (grad(v) - grad(v)^T) is the spin tensor.

Under pure rigid-body rotation with angular velocity omega = [0, 0, omega_z]:
    D = 0  and  Omega = [[0, -omega_z, 0], [omega_z, 0, 0], [0, 0, 0]]
An initial stress tensor s_0 rotated through angle theta = omega_z * t must satisfy:
    s(t) = R(theta) * s_0 * R(theta)^T
where R(theta) is the 2D rotation matrix in the xy plane.

This test verifies:
1. Deviatoric stress tracks R(theta) * s_0 * R(theta)^T over discrete rotation steps.
2. The equivalent von Mises stress is strictly conserved under rotation.
3. No spurious plastic strain is accumulated (eps_p == 0).
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, interior_mask


class TestJaumannRate(unittest.TestCase):
    def test_rigid_rotation_stress_invariance(self):
        """Rotate a pre-stressed block under pure rigid rotation and verify frame indifference."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)  # Centred on origin
        h = 3.0 * dx0

        # Build hypoelastic solid solver
        solver = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=1.0e7, nu=0.3, yield_stress=5.0e5, plasticity_model="linear",
            kernel_correction=True, pst_enabled=False
        )
        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)
        n_p = solver.num_particles

        # Initialise pre-existing deviatoric stress state s_0:
        # s_xx = +100 kPa, s_yy = -100 kPa, s_xy = 0
        s0_xx, s0_yy, s0_zz, s0_xy = 1.0e5, -1.0e5, 0.0, 0.0
        s0_matrix = np.array([[s0_xx, s0_xy, 0.0],
                              [s0_xy, s0_yy, 0.0],
                              [0.0,   0.0,   s0_zz]], dtype=np.float32)
        s_np = np.zeros((n_p, 3, 3), dtype=np.float32)
        s_np[:, 0, 0] = s0_xx
        s_np[:, 1, 1] = s0_yy
        s_np[:, 2, 2] = s0_zz
        s_np[:, 0, 1] = s0_xy
        s_np[:, 1, 0] = s0_xy
        solver.s = wp.from_numpy(s_np, dtype=wp.mat33, device="cuda:0")

        # Initial von Mises stress
        vm_0 = math.sqrt(1.5 * (s0_xx**2 + s0_yy**2 + s0_zz**2 + 2.0 * s0_xy**2))

        # Impose pure rigid body rotation v(x, y) = [-omega_z * y, +omega_z * x, 0]
        omega_z = 2.0  # rad/s
        v_np = np.zeros_like(pos)
        v_np[:, 0] = -omega_z * pos[:, 1]
        v_np[:, 1] = +omega_z * pos[:, 0]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Step forward for a total rotation angle theta
        total_theta = 0.0
        n_steps = 20
        for _ in range(n_steps):
            solver.step()
            total_theta += omega_z * float(solver.dt)
            # Re-enforce rigid velocity field on moved positions
            cur_pos = solver.dump()["position"]
            v_np[:, 0] = -omega_z * cur_pos[:, 1]
            v_np[:, 1] = +omega_z * cur_pos[:, 0]
            solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Theoretical rotated stress tensor: s_ref = R(theta) * s_0 * R(theta)^T
        c = math.cos(total_theta)
        s = math.sin(total_theta)
        R = np.array([[c, -s, 0.0],
                      [s,  c, 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        s_ref = R @ s0_matrix @ R.T

        dump = solver.dump()
        s_xx = dump["sigma_xx"][int_mask]
        s_yy = dump["sigma_yy"][int_mask]
        s_xy = dump["sigma_xy"][int_mask]
        vm = dump["von_mises"][int_mask]
        eps_p = dump["eps_plastic"][int_mask]

        # 1. Deviatoric stress components match analytical rotation in the interior
        mean_sxx = np.mean(s_xx)
        mean_syy = np.mean(s_yy)
        mean_sxy = np.mean(s_xy)

        rel_err_xx = abs(mean_sxx - s_ref[0, 0]) / vm_0
        rel_err_yy = abs(mean_syy - s_ref[1, 1]) / vm_0
        rel_err_xy = abs(mean_sxy - s_ref[0, 1]) / vm_0

        self.assertLess(
            rel_err_xx, 0.02,
            f"Rotated s_xx relative error {rel_err_xx:.4e} exceeds 2%"
        )
        self.assertLess(
            rel_err_yy, 0.02,
            f"Rotated s_yy relative error {rel_err_yy:.4e} exceeds 2%"
        )
        self.assertLess(
            rel_err_xy, 0.02,
            f"Rotated s_xy relative error {rel_err_xy:.4e} exceeds 2%"
        )

        # 2. Von Mises stress is preserved under pure rotation
        mean_vm = np.mean(vm)
        rel_err_vm = abs(mean_vm - vm_0) / vm_0
        self.assertLess(
            rel_err_vm, 0.01,
            f"Von Mises stress changed under rotation by {rel_err_vm:.4e} (expected < 1%)"
        )

        # 3. No plastic dissipation is induced by rigid rotation
        max_ep = np.max(eps_p)
        self.assertEqual(
            max_ep, 0.0,
            f"Spurious plastic strain detected under pure rotation: {max_ep:.4e}"
        )


if __name__ == "__main__":
    unittest.main()
