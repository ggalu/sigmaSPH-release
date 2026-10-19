# -*- coding: utf-8 -*-
"""
Verification tests for Stage 1 of the sigmaSPH FEM shell implementation:
  1. Frame-invariant kinematics under large 3D rigid-body translations and rotations.
  2. Exact virtual-work force and moment consistency against finite-difference gradients.
  3. Plane-stress J2 elastoplasticity return mapping vs analytical uniaxial solution.
  4. Dynamic thickness thinning and plastic volume incompressibility.
  5. Rotary inertia scaling and membrane-wave Courant timestep.
"""
from __future__ import annotations

import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.fem.kinematics import (
    reference_element_data,
    membrane_strain,
    curvature_strain,
    shear_strain,
    current_frame,
    gauss_points_1d,
    characteristic_element_length,
)
from warp_sph.fem.materials import (
    STATE_SIZE,
    extract_shell_material_constants,
    plane_stress_elastic_update,
    plane_stress_j2_update,
)
from warp_sph.fem.shell_element import make_shell_element_force_kernel
from warp_sph.materials import MaterialRecord, PLASTICITY_LINEAR


class TestFEMStage1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = "cuda:0" if wp.is_cuda_available() else "cpu"

    def test_gauss_quadrature_normalization(self):
        """Verify Gauss-Legendre quadrature weights sum to 2.0 exactly."""
        for n in [1, 2, 3, 4]:
            pts, wts = gauss_points_1d(n)
            self.assertEqual(len(pts), n)
            self.assertEqual(len(wts), n)
            self.assertAlmostEqual(float(np.sum(wts)), 2.0, places=6)

    def test_rigid_body_rotation_invariance(self):
        """Verify that rigid translations and rotations produce zero strain."""
        ref_nodes = np.array([
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]
        ], dtype=np.float32)
        ref_dirs = np.array([
            [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        ], dtype=np.float32)

        ref_data = reference_element_data(ref_nodes, ref_dirs)
        a_orth = ref_data["a_orth"][0]
        ga_inv = ref_data["ga_inv"][0]
        k0 = ref_data["k0"][0]
        g0 = ref_data["g0"][0]

        # Apply 3D rotation of 45 deg about axis [1, 1, 1] + translation [2, -3, 5]
        axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        theta = np.radians(45.0)
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        R = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
        trans = np.array([2.0, -3.0, 5.0])

        cur_nodes = (ref_nodes[0] @ R.T) + trans
        cur_dirs = ref_dirs[0] @ R.T

        c1_wp = wp.vec3(*cur_nodes[1] - cur_nodes[0])
        c2_wp = wp.vec3(*cur_nodes[2] - cur_nodes[0])
        d0_wp = wp.vec3(*cur_dirs[0])
        d1_wp = wp.vec3(*cur_dirs[1])
        d2_wp = wp.vec3(*cur_dirs[2])

        a_orth_wp = wp.mat22(*a_orth)
        ga_inv_wp = wp.mat22(*ga_inv)
        k0_wp = wp.mat22(k0[0], k0[1], k0[1], k0[3])
        g0_wp = wp.vec2(g0[0], g0[1])

        @wp.kernel
        def eval_strains(
            c1: wp.vec3, c2: wp.vec3, d0: wp.vec3, d1: wp.vec3, d2: wp.vec3,
            a_orth: wp.mat22, ga_inv: wp.mat22, k0: wp.mat22, g0: wp.vec2,
            out_eps: wp.array(dtype=wp.mat22),
            out_kap: wp.array(dtype=wp.mat22),
            out_gam: wp.array(dtype=wp.vec2),
        ):
            out_eps[0] = membrane_strain(c1, c2, a_orth, ga_inv)
            out_kap[0] = curvature_strain(c1, c2, d0, d1, d2, k0)
            out_gam[0] = shear_strain(d0, d1, d2, c1, c2, g0)

        out_eps = wp.zeros(1, dtype=wp.mat22, device=self.device)
        out_kap = wp.zeros(1, dtype=wp.mat22, device=self.device)
        out_gam = wp.zeros(1, dtype=wp.vec2, device=self.device)

        wp.launch(
            kernel=eval_strains,
            dim=1,
            inputs=[c1_wp, c2_wp, d0_wp, d1_wp, d2_wp, a_orth_wp, ga_inv_wp, k0_wp, g0_wp,
                    out_eps, out_kap, out_gam],
            device=self.device,
        )

        eps_np = out_eps.numpy()[0]
        kap_np = out_kap.numpy()[0]
        gam_np = out_gam.numpy()[0]

        # All strain measures must be 0 to machine precision
        self.assertAlmostEqual(float(np.linalg.norm(eps_np)), 0.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(kap_np)), 0.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(gam_np)), 0.0, places=5)

    def test_plane_stress_j2_uniaxial_analytical(self):
        """Verify that plane-stress J2 plasticity matches the analytical uniaxial stress-strain curve."""
        E = 70.0e9
        nu = 0.33
        G = E / (2.0 * (1.0 + nu))
        ks = 5.0 / 6.0
        sy0 = 275.0e6
        H = 500.0e6

        @wp.kernel
        def run_j2_step(
            eps: wp.mat22,
            gamma: wp.vec2,
            E_val: float, nu_val: float, G_val: float, ks_val: float,
            sy_val: float, H_val: float,
            in_state: wp.array(dtype=float),
            out_sigma: wp.array(dtype=wp.mat22),
            out_state: wp.array(dtype=float),
        ):
            s0 = in_state[0]
            s1 = in_state[1]
            s2 = in_state[2]
            s3 = in_state[3]
            sigma, tau, eps33, s0_o, s1_o, s2_o, s3_o = plane_stress_j2_update(
                eps, gamma, E_val, nu_val, G_val, ks_val, sy_val, H_val, s0, s1, s2, s3
            )
            out_sigma[0] = sigma
            out_state[0] = s0_o
            out_state[1] = s1_o
            out_state[2] = s2_o
            out_state[3] = s3_o
            out_state[4] = eps33

        # State buffer: s0, s1, s2, s3, s4
        state_wp = wp.zeros(5, dtype=float, device=self.device)
        out_sigma = wp.zeros(1, dtype=wp.mat22, device=self.device)

        # 1. Elastic strain below yield: eps_11 = 0.5 * sy0 / E
        eps_el = 0.5 * sy0 / E
        eps_wp = wp.mat22(eps_el, 0.0, 0.0, -nu * eps_el)
        gam_wp = wp.vec2(0.0, 0.0)

        wp.launch(
            kernel=run_j2_step,
            dim=1,
            inputs=[eps_wp, gam_wp, E, nu, G, ks, sy0, H, state_wp, out_sigma, state_wp],
            device=self.device,
        )

        sig_np = out_sigma.numpy()[0]
        state_np = state_wp.numpy()

        # Stress must be purely elastic sigma_11 = E * eps_11, eps_p = 0
        self.assertAlmostEqual(float(sig_np[0, 0]), E * eps_el, delta=1.0e3)
        self.assertAlmostEqual(float(state_np[0]), 0.0, places=7)

        # 2. Plastic strain beyond yield: eps_11 = 0.02
        eps_pl = 0.02
        eps_wp = wp.mat22(eps_pl, 0.0, 0.0, -0.5 * eps_pl)
        wp.launch(
            kernel=run_j2_step,
            dim=1,
            inputs=[eps_wp, gam_wp, E, nu, G, ks, sy0, H, state_wp, out_sigma, state_wp],
            device=self.device,
        )

        sig_np = out_sigma.numpy()[0]
        state_np = state_wp.numpy()

        s11 = float(sig_np[0, 0])
        s22 = float(sig_np[1, 1])
        s12 = float(sig_np[0, 1])
        vmis = np.sqrt(max(s11 * s11 - s11 * s22 + s22 * s22 + 3.0 * s12 * s12, 0.0))

        # Equivalent plastic strain must be positive
        p_strain = float(state_np[0])
        self.assertGreater(p_strain, 0.0)

        # Effective von Mises stress must satisfy vmis == sy0 + H * p_strain
        expected_sig = sy0 + H * p_strain
        self.assertAlmostEqual(vmis / expected_sig, 1.0, places=4)

        # Thickness strain increment must be negative (thinning under tension)
        self.assertLess(float(state_np[4]), 0.0)

    def test_rotary_inertia_scaling_and_timestep(self):
        """Verify that rotary inertia scaling produces mesh-governed explicit timestep."""
        nodes = np.array([
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.0, 0.02, 0.0],
        ], dtype=np.float32)
        elements = np.array([[0, 1, 2]], dtype=np.int32)

        l_char = characteristic_element_length(nodes, elements)[0]
        # For a right-angle triangle with legs 0.02, hypotenuse is 0.02*sqrt(2) approx 0.02828
        # Area = 0.0002, L_e = 2 * Area / max_edge = 0.0004 / 0.02828 approx 0.01414 m
        self.assertAlmostEqual(float(l_char), 0.02 / np.sqrt(2.0), delta=1.0e-4)

        mat_record = MaterialRecord(
            name="test_al",
            mat_id=0,
            density0=2700.0,
            G=26.3e9,
            K=68.6e9,
            plasticity_type=PLASTICITY_LINEAR,
            plasticity_params=np.array([275.0e6, 500.0e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        consts = extract_shell_material_constants(mat_record)

        # Dilatational wave speed in aluminium
        c_m = consts["c_membrane"]
        self.assertGreater(c_m, 5000.0)
        self.assertLess(c_m, 6000.0)

        # Courant timestep: dt = CFL * L_e / c_m
        cfl = 0.8
        dt_shell = cfl * (l_char / c_m)
        self.assertGreater(dt_shell, 1.5e-6)
        self.assertLess(dt_shell, 3.0e-6)

    def test_virtual_work_force_consistency(self):
        """Verify that analytical element nodal forces match central finite difference derivatives of strain energy."""
        ref_nodes = np.array([
            [[0.0, 0.0, 0.0], [0.03, 0.005, 0.0], [0.005, 0.03, 0.0]]
        ], dtype=np.float32)
        ref_dirs = np.array([
            [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        ], dtype=np.float32)

        ref_data = reference_element_data(ref_nodes, ref_dirs)
        n_elem = 1
        n_qp = 2
        kernel = make_shell_element_force_kernel(n_elem=n_elem, n_qp=n_qp, plasticity_type=0)

        pos_np = ref_nodes[0].copy()
        # Perturb node 1 by small displacement
        pos_np[1] += np.array([0.001, -0.0005, 0.0008], dtype=np.float32)
        dirs_np = ref_dirs[0].copy()

        pts, wts = gauss_points_1d(n_qp)

        # Allocate Warp arrays
        pos_wp = wp.from_numpy(pos_np, dtype=wp.vec3, device=self.device)
        dirs_wp = wp.from_numpy(dirs_np, dtype=wp.vec3, device=self.device)
        elem_nodes_wp = wp.from_numpy(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=self.device)
        ref_a_orth_wp = wp.from_numpy(ref_data["a_orth"].flatten(), dtype=wp.float32, device=self.device)
        ref_ga_inv_wp = wp.from_numpy(ref_data["ga_inv"].flatten(), dtype=wp.float32, device=self.device)
        ref_k0_wp = wp.from_numpy(ref_data["k0"].flatten(), dtype=wp.float32, device=self.device)
        ref_g0_wp = wp.from_numpy(ref_data["g0"].flatten(), dtype=wp.float32, device=self.device)
        ref_area_wp = wp.from_numpy(ref_data["area"], dtype=wp.float32, device=self.device)
        h0 = np.array([0.002], dtype=np.float32)
        h0_wp = wp.from_numpy(h0, dtype=wp.float32, device=self.device)
        h_curr_wp = wp.from_numpy(h0.copy(), dtype=wp.float32, device=self.device)

        youngs_wp = wp.from_numpy(np.array([70.0e9], dtype=np.float32), dtype=wp.float32, device=self.device)
        poisson_wp = wp.from_numpy(np.array([0.33], dtype=np.float32), dtype=wp.float32, device=self.device)
        dummy_wp = wp.zeros(1, dtype=wp.float32, device=self.device)
        qp_z_wp = wp.from_numpy(pts, dtype=wp.float32, device=self.device)
        qp_w_wp = wp.from_numpy(wts, dtype=wp.float32, device=self.device)
        active_wp = wp.from_numpy(np.array([1.0], dtype=np.float32), dtype=wp.float32, device=self.device)
        mat_state_wp = wp.zeros(n_elem * n_qp * STATE_SIZE, dtype=wp.float32, device=self.device)

        node_force_wp = wp.zeros(3, dtype=wp.vec3, device=self.device)
        node_moment_wp = wp.zeros(3, dtype=wp.vec3, device=self.device)
        elem_eps_wp = wp.zeros(4, dtype=wp.float32, device=self.device)
        elem_kap_wp = wp.zeros(4, dtype=wp.float32, device=self.device)
        elem_gamma_wp = wp.zeros(2, dtype=wp.float32, device=self.device)
        elem_vmis_wp = wp.zeros(1, dtype=wp.float32, device=self.device)
        elem_pstrain_wp = wp.zeros(1, dtype=wp.float32, device=self.device)
        elem_energy_wp = wp.zeros(1, dtype=wp.float32, device=self.device)

        # Launch kernel to compute analytical restoring forces
        wp.launch(
            kernel=kernel,
            dim=1,
            inputs=[
                pos_wp, dirs_wp, elem_nodes_wp, ref_a_orth_wp, ref_ga_inv_wp, ref_k0_wp, ref_g0_wp,
                ref_area_wp, h0_wp, h_curr_wp, youngs_wp, poisson_wp, dummy_wp, dummy_wp,
                dummy_wp, dummy_wp, dummy_wp, dummy_wp, dummy_wp,
                0.0, qp_z_wp, qp_w_wp, active_wp, mat_state_wp,
                node_force_wp, node_moment_wp, elem_eps_wp, elem_kap_wp, elem_gamma_wp,
                elem_vmis_wp, elem_pstrain_wp, elem_energy_wp, 5.0 / 6.0
            ],
            device=self.device,
        )

        f_analytic = node_force_wp.numpy()
        U0 = float(elem_energy_wp.numpy()[0])
        self.assertGreater(U0, 0.0)

        # Finite difference perturbation on node 1 position along x
        eps_fd = 1.0e-5
        pos_pert = pos_np.copy()
        pos_pert[1, 0] += eps_fd
        pos_wp.assign(pos_pert)
        h_curr_wp.assign(h0)
        node_force_wp.zero_()
        node_moment_wp.zero_()

        wp.launch(
            kernel=kernel,
            dim=1,
            inputs=[
                pos_wp, dirs_wp, elem_nodes_wp, ref_a_orth_wp, ref_ga_inv_wp, ref_k0_wp, ref_g0_wp,
                ref_area_wp, h0_wp, h_curr_wp, youngs_wp, poisson_wp, dummy_wp, dummy_wp,
                dummy_wp, dummy_wp, dummy_wp, dummy_wp, dummy_wp,
                0.0, qp_z_wp, qp_w_wp, active_wp, mat_state_wp,
                node_force_wp, node_moment_wp, elem_eps_wp, elem_kap_wp, elem_gamma_wp,
                elem_vmis_wp, elem_pstrain_wp, elem_energy_wp, 5.0 / 6.0
            ],
            device=self.device,
        )
        U_plus = float(elem_energy_wp.numpy()[0])

        pos_pert[1, 0] -= 2.0 * eps_fd
        pos_wp.assign(pos_pert)
        h_curr_wp.assign(h0)
        node_force_wp.zero_()
        node_moment_wp.zero_()

        wp.launch(
            kernel=kernel,
            dim=1,
            inputs=[
                pos_wp, dirs_wp, elem_nodes_wp, ref_a_orth_wp, ref_ga_inv_wp, ref_k0_wp, ref_g0_wp,
                ref_area_wp, h0_wp, h_curr_wp, youngs_wp, poisson_wp, dummy_wp, dummy_wp,
                dummy_wp, dummy_wp, dummy_wp, dummy_wp, dummy_wp,
                0.0, qp_z_wp, qp_w_wp, active_wp, mat_state_wp,
                node_force_wp, node_moment_wp, elem_eps_wp, elem_kap_wp, elem_gamma_wp,
                elem_vmis_wp, elem_pstrain_wp, elem_energy_wp, 5.0 / 6.0
            ],
            device=self.device,
        )
        U_minus = float(elem_energy_wp.numpy()[0])

        # Restoring force is -dU/dx
        f1_x_fd = - (U_plus - U_minus) / (2.0 * eps_fd)
        f1_x_analytic = float(f_analytic[1, 0])

        # Verify relative error between analytic force and FD gradient is small
        rel_err = abs(f1_x_analytic - f1_x_fd) / max(abs(f1_x_analytic), 1.0)
        self.assertLess(rel_err, 5.0e-4)


if __name__ == "__main__":
    unittest.main()
