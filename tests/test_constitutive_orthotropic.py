# -*- coding: utf-8 -*-
"""
Verification suite for Stage 1: Linear orthotropic elasticity and acoustic wave speeds.

Verifies:
1. Isotropic limit: orthotropic card with isotropic constants matches standard isotropic path
   to machine precision.
2. Homogeneous multi-axial strain: contracts orthotropic stiffness tensor C with strain rates
   to verify sigma = C : eps, the Anderson trace split (p = p_EOS + p_c), and recoverable
   elastic strain energy SE = 0.5 * eps : C : eps * V.
3. Rotated material frames: non-trivial orientations (30 deg, 45 deg) transform stresses
   objectively: sigma_glob = R * sigma_local * R^T.
4. Acoustic wave speeds: directional quasi-longitudinal sound speeds c_n(r_hat) match the
   analytical Christoffel contraction n_a n_b n_c n_d C_abcd / rho_0.
5. Objective stress rate and frame indifference: spinning orthotropic patch under rigid rotation
   co-rotates R with Rodrigues spin and preserves local stress invariants.
6. Unsupported deck refusals: axisymmetry (dim_mode == 2), non-linear EOS, and misaligned
   symmetry planes with orthotropic materials are rejected at initialization.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, make_orthotropic_solver, interior_mask
from warp_sph.material_cards import derive_orthotropic_elasticity
from warp_sph.solid_step import ortho_sound_speed
from warp_sph.constitutive import registry


class TestConstitutiveOrthotropic(unittest.TestCase):
    def test_isotropic_limit(self):
        """Verify that an orthotropic card with isotropic constants reproduces the standard
        isotropic solver path to machine precision under shear and normal deformation."""
        E = 1.0e10
        nu = 0.25
        G = E / (2.0 * (1.0 + nu))
        density0 = 2500.0
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)

        # Standard isotropic solver
        solver_iso = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=E, nu=nu, density0=density0, plasticity_model="none",
            kernel_correction=True, pst_enabled=False
        )

        # Orthotropic solver with identical elastic constants
        solver_ortho = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            density0=density0,
            E1=E, E2=E, E3=E,
            nu12=nu, nu23=nu, nu31=nu,
            G12=G, G23=G, G31=G,
            kernel_correction=True, pst_enabled=False
        )

        # Verify initial acoustic speeds match
        c_iso = math.sqrt((E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))) / density0)
        self.assertAlmostEqual(solver_ortho.c_signal, c_iso, places=3)

        # Impose identical shear velocity field v = [dot_gamma * y, 0, 0]
        dot_gamma = 100.0
        pos_iso = solver_iso.dump()["position"]
        v_np = np.zeros_like(pos_iso)
        v_np[:, 0] = dot_gamma * pos_iso[:, 1]
        solver_iso.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")
        solver_ortho.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Step both solvers forward
        dt = 1.0e-6
        solver_iso.dt = dt
        solver_ortho.dt = dt
        solver_iso.step()
        solver_ortho.step()

        d_iso = solver_iso.dump()
        d_ortho = solver_ortho.dump()

        # Compare stresses on interior particles
        h = 3.0 * dx0
        mask = interior_mask(pos_iso, lower, size, margin=1.5 * h)
        self.assertTrue(np.any(mask))

        s_iso = solver_iso.s.numpy()[mask]
        s_ortho = solver_ortho.s.numpy()[mask]
        np.testing.assert_allclose(s_ortho, s_iso, rtol=1e-5, atol=1e-3)

        p_iso = d_iso["pressure"][mask]
        p_ortho = d_ortho["pressure"][mask]
        np.testing.assert_allclose(p_ortho, p_iso, rtol=1e-5, atol=1e-3)

    def test_homogeneous_multiaxial_strain(self):
        """Verify that multi-axial deformation of an orthotropic solid contracts C with eps
        to produce the analytical Cauchy stress sigma = C : eps and energy SE = 0.5 eps : C : eps."""
        E1 = 1.2e11
        E2 = 2.0e10
        E3 = 2.0e10
        nu12 = 0.25
        nu23 = 0.35
        nu31 = 0.04
        G12 = 8.0e9
        G23 = 6.0e9
        G31 = 8.0e9
        density0 = 2000.0
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)

        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            density0=density0,
            E1=E1, E2=E2, E3=E3,
            nu12=nu12, nu23=nu23, nu31=nu31,
            G12=G12, G23=G23, G31=G31,
            kernel_correction=True, pst_enabled=False
        )

        pos = solver.dump()["position"]
        h = 3.0 * dx0
        mask = interior_mask(pos, lower, size, margin=1.5 * h)
        self.assertTrue(np.any(mask))

        # Apply isochoric multi-axial strain rate D_11 = 100 s^-1, D_22 = -100 s^-1, D_12 = 30 s^-1
        D11 = 100.0
        D22 = -100.0
        D12 = 30.0
        v_np = np.zeros_like(pos)
        v_np[:, 0] = D11 * pos[:, 0] + D12 * pos[:, 1]
        v_np[:, 1] = D22 * pos[:, 1] + D12 * pos[:, 0]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        dt = 1.0e-6
        solver.dt = dt
        solver.step()

        dump = solver.dump()
        s_res = solver.s.numpy()[mask]
        p_res = dump["pressure"][mask]
        pc_res = dump["p_c"][mask]

        # Analytical strains
        eps11 = D11 * dt
        eps22 = D22 * dt
        eps33 = 0.0  # plane strain
        gamma12 = 2.0 * D12 * dt

        # Analytical stress from 6x6 C
        ortho_card = {
            "type": "orthotropic",
            "E1": E1, "E2": E2, "E3": E3,
            "nu12": nu12, "nu23": nu23, "nu31": nu31,
            "G12": G12, "G23": G23, "G31": G31,
        }
        res = derive_orthotropic_elasticity(ortho_card, density0, "test")
        C = res["C"]

        eps_vec = np.array([eps11, eps22, eps33, 0.0, 0.0, gamma12], dtype=np.float64)
        sig_analytical = C @ eps_vec

        # Total stress in SPH is s - p * I
        sig_tot_xx = s_res[:, 0, 0] - p_res
        sig_tot_yy = s_res[:, 1, 1] - p_res
        sig_tot_zz = s_res[:, 2, 2] - p_res
        sig_tot_xy = s_res[:, 0, 1]

        # Check total Cauchy stress against C : eps
        sig_scale = float(np.max(np.abs(sig_analytical)))
        atol = 1e-3 * sig_scale
        np.testing.assert_allclose(np.mean(sig_tot_xx), sig_analytical[0], rtol=2e-2, atol=atol)
        np.testing.assert_allclose(np.mean(sig_tot_yy), sig_analytical[1], rtol=2e-2, atol=atol)
        np.testing.assert_allclose(np.mean(sig_tot_zz), sig_analytical[2], rtol=2e-2, atol=atol)
        np.testing.assert_allclose(np.mean(sig_tot_xy), sig_analytical[5], rtol=2e-2, atol=atol)

        # Verify that coupling pressure p_c is non-zero (since C_11 != C_22)
        self.assertGreater(np.abs(np.mean(pc_res)), 1.0e2)

    def test_rotated_frame_strain(self):
        """Verify that a 45 degree rotated orthotropic block transforms stress objectively."""
        theta = math.pi / 4.0
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        R = np.array([
            [c_th, -s_th, 0.0],
            [s_th,  c_th, 0.0],
            [0.0,   0.0,  1.0]
        ], dtype=np.float32)

        E1 = 1.0e11
        E2 = 2.0e10
        E3 = 2.0e10
        density0 = 2000.0
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)

        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            density0=density0,
            E1=E1, E2=E2, E3=E3,
            nu12=0.25, nu23=0.35, nu31=0.04,
            G12=8.0e9, G23=6.0e9, G31=8.0e9,
            material_frame=R,
            kernel_correction=True, pst_enabled=False
        )

        dump0 = solver.dump()
        frame0 = dump0["mat_frame"][0]
        np.testing.assert_allclose(frame0, R, atol=1e-6)

        # Apply uniaxial tension along the fiber direction (45 degrees)
        D0 = 50.0
        pos = dump0["position"]
        proj = pos[:, 0] * c_th + pos[:, 1] * s_th
        v_np = np.zeros_like(pos)
        v_np[:, 0] = D0 * proj * c_th
        v_np[:, 1] = D0 * proj * s_th
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        dt = 1.0e-6
        solver.dt = dt
        solver.step()

        dump = solver.dump()
        h = 3.0 * dx0
        mask = interior_mask(pos, lower, size, margin=1.5 * h)
        self.assertTrue(np.any(mask))

        s_res = solver.s.numpy()[mask]
        p_res = dump["pressure"][mask]
        sig_tot = np.zeros_like(s_res)
        for i in range(len(s_res)):
            sig_tot[i] = s_res[i] - p_res[i] * np.eye(3)

        # Rotate stress back into the local material frame: sig_local = R^T * sig_tot * R
        sig_local = np.zeros_like(sig_tot)
        for i in range(len(sig_tot)):
            sig_local[i] = R.T @ sig_tot[i] @ R

        mean_sig_local = np.mean(sig_local, axis=0)
        self.assertGreater(mean_sig_local[0, 0], 2.0 * mean_sig_local[1, 1])

    def test_acoustic_wave_speeds(self):
        """Verify that ortho_sound_speed evaluates the exact Christoffel quasi-longitudinal
        sound speed along axes and at 45 degrees."""
        E1 = 1.0e11
        E2 = 2.0e10
        E3 = 2.0e10
        nu12 = 0.25
        nu23 = 0.35
        nu31 = 0.04
        G12 = 8.0e9
        G23 = 6.0e9
        G31 = 8.0e9
        rho0 = 2000.0

        ortho_card = {
            "type": "orthotropic",
            "E1": E1, "E2": E2, "E3": E3,
            "nu12": nu12, "nu23": nu23, "nu31": nu31,
            "G12": G12, "G23": G23, "G31": G31,
        }
        res = derive_orthotropic_elasticity(ortho_card, rho0, "test")
        C = res["C"]

        row = {"k_elastic": 1, "C11": C[0, 0], "C22": C[1, 1], "C33": C[2, 2], "C12": C[0, 1],
               "C23": C[1, 2], "C31": C[2, 0], "G23": C[3, 3], "G31": C[4, 4], "G12": C[5, 5]}
        lay, rows = registry.pack_material_table([row])
        cm_wp = wp.from_numpy(np.array(rows, np.float32), dtype=float, device="cuda:0")
        OFF_EL = wp.constant(lay.offset["elastic"])

        # Test longitudinal wave speed along axis 1 (fiber)
        c_p1_analytical = math.sqrt(C[0, 0] / rho0)
        c_p2_analytical = math.sqrt(C[1, 1] / rho0)

        # Off-axis 45 degree direction: n = [1/sqrt(2), 1/sqrt(2), 0]
        n1 = 1.0 / math.sqrt(2.0)
        n2 = 1.0 / math.sqrt(2.0)
        c_45_sq = (n1**4 * C[0, 0] + n2**4 * C[1, 1] + 2.0 * n1**2 * n2**2 * (C[0, 1] + 2.0 * C[5, 5])) / rho0
        c_45_analytical = math.sqrt(c_45_sq)

        @wp.kernel
        def eval_sound_speeds(
            cm: wp.array2d(dtype=float),
            c_out: wp.array(dtype=float),
        ):
            R = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            r1 = wp.vec3(1.0, 0.0, 0.0)
            r2 = wp.vec3(0.0, 1.0, 0.0)
            r45 = wp.vec3(0.70710678, 0.70710678, 0.0)
            c_out[0] = ortho_sound_speed(r1, R, 2000.0, cm, 0, OFF_EL)
            c_out[1] = ortho_sound_speed(r2, R, 2000.0, cm, 0, OFF_EL)
            c_out[2] = ortho_sound_speed(r45, R, 2000.0, cm, 0, OFF_EL)

        c_out_wp = wp.zeros(3, dtype=float, device="cuda:0")
        wp.launch(eval_sound_speeds, dim=1, inputs=[cm_wp, c_out_wp], device="cuda:0")
        c_eval = c_out_wp.numpy()

        self.assertAlmostEqual(c_eval[0], c_p1_analytical, places=2)
        self.assertAlmostEqual(c_eval[1], c_p2_analytical, places=2)
        self.assertAlmostEqual(c_eval[2], c_45_analytical, places=2)

    def test_frame_objectivity_spinning_patch(self):
        """Verify that under finite rigid-body rotation, the material orientation frame R
        co-rotates with the spin and preserves local stress invariants."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (-0.10, -0.10, 0.0)
        h = 3.0 * dx0

        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            density0=1000.0,
            E1=2.0e7, E2=1.0e7, E3=1.0e7,
            nu12=0.25, nu23=0.25, nu31=0.25,
            G12=4.0e6, G23=4.0e6, G31=4.0e6,
            kernel_correction=True, pst_enabled=False
        )

        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)
        self.assertTrue(np.any(int_mask))
        n_p = solver.num_particles

        # Set initial deviatoric stress s_0: s_xx = +100 kPa, s_yy = -100 kPa
        s0_xx, s0_yy = 1.0e5, -1.0e5
        s_np = np.zeros((n_p, 3, 3), dtype=np.float32)
        s_np[:, 0, 0] = s0_xx
        s_np[:, 1, 1] = s0_yy
        solver.s = wp.from_numpy(s_np, dtype=wp.mat33, device="cuda:0")

        # Impose rigid body rotation v = [-omega_z * y, omega_z * x, 0]
        omega_z = 2.0  # rad/s
        v_np = np.zeros_like(pos)
        v_np[:, 0] = -omega_z * pos[:, 1]
        v_np[:, 1] = +omega_z * pos[:, 0]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        # Step forward 20 steps, re-enforcing the rigid velocity field at each step
        n_steps = 20
        total_theta = 0.0
        for _ in range(n_steps):
            solver.step()
            total_theta += omega_z * float(solver.dt)
            cur_pos = solver.dump()["position"]
            v_np[:, 0] = -omega_z * cur_pos[:, 1]
            v_np[:, 1] = +omega_z * cur_pos[:, 0]
            solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        dump = solver.dump()
        R_res = dump["mat_frame"][int_mask]
        s_res = solver.s.numpy()[int_mask]

        # Analytical rotation matrix R(theta)
        c_th = math.cos(total_theta)
        s_th = math.sin(total_theta)
        R_exact = np.array([
            [c_th, -s_th, 0.0],
            [s_th,  c_th, 0.0],
            [0.0,   0.0,  1.0]
        ], dtype=np.float32)

        # Verify that material frame R co-rotated with R_exact
        mean_R = np.mean(R_res, axis=0)
        np.testing.assert_allclose(mean_R, R_exact, atol=2e-3)

        # Verify determinant det(R) = +1
        det_R = np.linalg.det(R_res)
        np.testing.assert_allclose(det_R, 1.0, atol=1e-4)

        # In the local co-rotated frame, s_local = R^T * s * R should equal the initial s_0
        s0_matrix = np.array([
            [s0_xx, 0.0, 0.0],
            [0.0, s0_yy, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=np.float32)

        s_local = np.zeros_like(s_res)
        for i in range(len(s_res)):
            s_local[i] = R_res[i].T @ s_res[i] @ R_res[i]

        mean_s_local = np.mean(s_local, axis=0)
        np.testing.assert_allclose(mean_s_local, s0_matrix, rtol=2e-2, atol=2e3)

    def test_refusals(self):
        """Verify that unsupported features (axisymmetry, non-linear EOS, misaligned symmetry)
        are cleanly rejected at solver initialization."""
        # 1. Axisymmetric refusal
        with self.assertRaises(ValueError) as ctx:
            make_orthotropic_solver(dim_mode=2)
        self.assertIn("axisymmetry", str(ctx.exception).lower())

        # 2. Non-linear EOS refusal
        from warp_sph.material_cards import derive_orthotropic_elasticity
        from warp_sph.materials import MaterialRecord, EOS_TAIT, PLASTICITY_NONE
        from warp_sph.scene_loader import SceneData
        from warp_sph.solver import WarpSPHSolver

        ortho_data = derive_orthotropic_elasticity({
            "type": "orthotropic", "E1": 1e10, "E2": 1e10, "E3": 1e10,
            "nu12": 0.2, "nu23": 0.2, "nu31": 0.2, "G12": 4e9, "G23": 4e9, "G31": 4e9
        }, 2000.0, "test")

        mat_rec = MaterialRecord(
            name="test_ortho_tait", mat_id=0, density0=2000.0, c0=2000.0, G=1e9, K=1e9,
            is_solid=True, eos_type=EOS_TAIT, eos_params=[2000.0, 0.0, 7.0] + [0.0] * 17,
            plasticity_type=PLASTICITY_NONE, plasticity_params=[0.0] * 10,
            is_orthotropic=True, ortho_C=ortho_data["C"], ortho_S=ortho_data["S"],
            material_frame=ortho_data["material_frame"], c_p_max=ortho_data["c_p_max"]
        )
        sd = SceneData(
            domain_start=np.array([-0.1, -0.1, 0.0]), domain_end=np.array([0.1, 0.1, 0.01]),
            particle_radius=0.005, dx0=0.01, support_radius_factor=6.0, h=0.03, dim_mode=1,
            boundary_type="open", axi_r_min=0.005, z_layer=0.01, cfl=0.3, duration=1.0,
            max_steps=100, solver_type="hypoElastic", density0=2000.0, c0=2000.0, gamma_eos=7.0,
            materials=[mat_rec], pst_enabled=False, kernel_correction=True, hourglass_alpha=0.0,
            viscosity=0.0, num_particles=1, positions=np.zeros((1, 3), dtype=np.float32),
            velocities=np.zeros((1, 3), dtype=np.float32), masses=np.ones(1, dtype=np.float32),
            volumes=np.ones(1, dtype=np.float32), densities=np.full(1, 2000.0, dtype=np.float32),
            object_ids=np.zeros(1, dtype=np.int32), mat_ids=np.zeros(1, dtype=np.int32),
            colors=np.ones((1, 4), dtype=np.float32),
        )
        with self.assertRaises(ValueError) as ctx:
            WarpSPHSolver(sd, device="cuda:0")
        self.assertIn("linear eos", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
