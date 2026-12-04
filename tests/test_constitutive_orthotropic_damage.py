# -*- coding: utf-8 -*-
"""
Verification suite for Stage 2 orthotropic directional damage and failure.

Tests:
1. Single-mode failure initiation (modes 1t, 1c, 2t, 3t, 12) against strength limits.
2. Unilateral contact: complete tensile delamination (D_3t = 1) carries zero tension but
   closes and carries full compression upon strain reversal.
3. Energy regularization: post-failure softening regularized by G_f dissipates mesh-objective energy.
4. Restart bit-identity: continuing from a restart frame reproduces uninterrupted state bit for bit.
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import warp as wp

# Ensure repo root and tests are in sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from warp_sph.solver import WarpSPHSolver
from tests.testkit import make_orthotropic_solver, interior_mask


def impose_linear_velocity(solver, L_mat):
    """Set particle velocities according to homogeneous velocity gradient v = L @ x."""
    pos = solver.dump()["position"]
    v_np = np.dot(pos, L_mat.T)
    solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device=solver.device)


class TestConstitutiveOrthotropicDamage(unittest.TestCase):

    def test_single_mode_failure_strengths(self):
        """Verify that single-mode strain paths initiate failure at specified strength thresholds."""
        E1 = 1.0e11   # 100 GPa
        E2 = 5.0e10   # 50 GPa
        E3 = 2.0e10   # 20 GPa
        nu12 = 0.15
        nu23 = 0.20
        nu31 = 0.20
        G12 = 2.0e10  # 20 GPa
        G23 = 1.0e10  # 10 GPa
        G31 = 1.0e10  # 10 GPa

        XT = 2.0e8    # 200 MPa
        XC = 4.0e8    # 400 MPa
        YT = 1.0e8    # 100 MPa
        YC = 2.0e8    # 200 MPa
        ZT = 5.0e7    # 50 MPa
        S12 = 8.0e7   # 80 MPa
        S23 = 6.0e7   # 60 MPa
        S31 = 6.0e7   # 60 MPa

        damage_dict = {
            "XT": XT, "XC": XC,
            "YT": YT, "YC": YC,
            "ZT": ZT,
            "S12": S12, "S23": S23, "S31": S31,
            "Gf_XT": 1.0e4, "Gf_XC": 2.0e4,
            "Gf_YT": 5.0e3, "Gf_YC": 1.0e4,
            "Gf_ZT": 2.5e3,
            "Gf_S12": 4.0e3, "Gf_S23": 3.0e3, "Gf_S31": 3.0e3,
            "criterion": 0.0,  # direct max stress for clean single-mode comparison
        }

        # Format: (mode_name, L_mat, component_key, strength, is_tensile, max_steps)
        L_t1 = np.zeros((3, 3), dtype=np.float32); L_t1[0, 0] = 100.0
        L_c1 = np.zeros((3, 3), dtype=np.float32); L_c1[0, 0] = -100.0
        L_t2 = np.zeros((3, 3), dtype=np.float32); L_t2[1, 1] = 100.0
        L_t3 = np.zeros((3, 3), dtype=np.float32); L_t3[2, 2] = 100.0
        L_s12 = np.zeros((3, 3), dtype=np.float32); L_s12[0, 1] = 50.0; L_s12[1, 0] = 50.0

        modes = [
            ("tension_1", L_t1, "sigma_xx", XT, True, 30),
            ("compression_1", L_c1, "sigma_xx", XC, False, 50),
            ("tension_2", L_t2, "sigma_yy", YT, True, 30),
            ("tension_3", L_t3, "sigma_zz", ZT, True, 35),
            ("shear_12", L_s12, "sigma_xy", S12, True, 50),
        ]

        for mode_name, L_mat, comp_key, strength, is_tensile, max_steps in modes:
            with self.subTest(mode=mode_name):
                dx0 = 0.01
                lower = (-0.03, -0.03, -0.03)
                size = (0.06, 0.06, 0.06)
                solver = make_orthotropic_solver(
                    lower=lower,
                    size=size,
                    dx0=dx0,
                    dim_mode=0,  # 3D to admit all normal and shear components
                    density0=2000.0,
                    E1=E1, E2=E2, E3=E3,
                    nu12=nu12, nu23=nu23, nu31=nu31,
                    G12=G12, G23=G23, G31=G31,
                    damage_dict=damage_dict,
                )

                mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * dx0)
                self.assertTrue(np.any(mask))

                peak_stress = 0.0
                damage_initiated = False

                for step in range(max_steps):
                    impose_linear_velocity(solver, L_mat)
                    solver.step()
                    d = solver.dump()

                    sig_comp = d[comp_key][mask]
                    mean_sig = float(np.mean(sig_comp))
                    p_mean = float(np.mean(d["pressure"][mask]))
                    # Compressive modes are driven by deviatoric stress excess -s_ii vs (2/3) X_C
                    target_strength = strength if is_tensile else (2.0 / 3.0) * strength
                    val_check = mean_sig if is_tensile else -(mean_sig + p_mean)
                    peak_stress = max(peak_stress, val_check)

                    max_d = float(np.max(d["damage"][mask]))
                    if max_d > 1.0e-4:
                        damage_initiated = True
                        break

                self.assertTrue(damage_initiated, f"Damage failed to initiate for {mode_name}")
                rel_diff = abs(peak_stress - target_strength) / target_strength
                self.assertLess(rel_diff, 0.08, f"{mode_name} peak deviatoric/normal stress {peak_stress:.3e} vs target {target_strength:.3e}")

    def test_unloading_reloading_unilateral_contact(self):
        """Verify crack closure: failed delamination (D_3t = 1) carries no tension, but full compression."""
        E1 = 1.0e11
        E2 = 5.0e10
        E3 = 2.0e10
        ZT = 2.0e7    # 20 MPa
        Gf_ZT = 2.0e2 # 200 J/m^2 (small fracture energy for rapid softening)

        damage_dict = {
            "XT": 1.0e30, "XC": 1.0e30,
            "YT": 1.0e30, "YC": 1.0e30,
            "ZT": ZT,
            "S12": 1.0e30, "S23": 1.0e30, "S31": 1.0e30,
            "Gf_ZT": Gf_ZT,
            "criterion": 0.0,
        }

        dx0 = 0.01
        lower = (-0.03, -0.03, -0.03)
        size = (0.06, 0.06, 0.06)
        solver = make_orthotropic_solver(
            lower=lower,
            size=size,
            dx0=dx0,
            dim_mode=0,
            density0=2000.0,
            E1=E1, E2=E2, E3=E3,
            nu12=0.2, nu23=0.2, nu31=0.2,
            G12=2.0e10, G23=1.0e10, G31=1.0e10,
            damage_dict=damage_dict,
        )

        mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * dx0)
        self.assertTrue(np.any(mask))

        # 1. Pull in tension along z until D_3t reaches ~1.0
        L_tens = np.zeros((3, 3), dtype=np.float32)
        L_tens[2, 2] = 200.0

        for _ in range(60):
            impose_linear_velocity(solver, L_tens)
            solver.step()

        d = solver.dump()
        d_delam = d["d_delam"][mask]
        self.assertGreater(float(np.mean(d_delam)), 0.99, "Delamination should have reached full failure")

        # 2. Check that further tensile deformation produces negligible tensile stress
        impose_linear_velocity(solver, L_tens)
        solver.step()
        d = solver.dump()
        sig_zz_failed_tension = float(np.mean(d["sigma_zz"][mask]))
        self.assertLess(abs(sig_zz_failed_tension), 0.05 * ZT, "Cracked plane must not sustain significant tension")

        # 3. Reverse strain into compression (dot_eps_zz < 0)
        L_comp = np.zeros((3, 3), dtype=np.float32)
        L_comp[2, 2] = -200.0

        compressive_stresses = []
        for _ in range(25):
            impose_linear_velocity(solver, L_comp)
            solver.step()
            d = solver.dump()
            compressive_stresses.append(float(np.mean(d["sigma_zz"][mask])))

        # Under compression, stress must become negative (compressive) and grow significantly
        final_comp_sig = compressive_stresses[-1]
        self.assertLess(final_comp_sig, -1.0e7, "Crack closure must restore compressive load carrying capability")

    def test_fracture_energy_regularisation(self):
        """Verify that energy dissipation per unit crack area is objective across lattice spacings."""
        XT = 1.0e8    # 100 MPa
        Gf = 10000.0  # 10 kJ/m^2

        damage_dict = {
            "XT": XT, "XC": 1.0e30,
            "YT": 1.0e30, "YC": 1.0e30,
            "ZT": 1.0e30,
            "S12": 1.0e30, "S23": 1.0e30, "S31": 1.0e30,
            "Gf_XT": Gf,
            "criterion": 0.0,
        }

        spacings = [0.01, 0.005]
        dissipated_energies = []

        for dx0 in spacings:
            lower = (-0.03, -0.03, -0.03)
            size = (0.06, 0.06, 0.06)
            solver = make_orthotropic_solver(
                lower=lower,
                size=size,
                dx0=dx0,
                dim_mode=0,
                density0=2000.0,
                E1=1.0e11, E2=5.0e10, E3=2.0e10,
                nu12=0.2, nu23=0.2, nu31=0.2,
                G12=2.0e10, G23=1.0e10, G31=1.0e10,
                damage_dict=damage_dict,
            )
            mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * dx0)

            L_mat = np.zeros((3, 3), dtype=np.float32)
            L_mat[0, 0] = 200.0

            # Integrate stress * strain increment in interior until complete softening
            work_vol = 0.0
            dt = solver.dt
            for step in range(400):
                d_old = solver.dump()
                impose_linear_velocity(solver, L_mat)
                solver.step()
                d_new = solver.dump()

                sig_x_avg = 0.5 * (np.mean(d_old["sigma_xx"][mask]) + np.mean(d_new["sigma_xx"][mask]))
                deps_x = L_mat[0, 0] * dt
                work_vol += sig_x_avg * deps_x

                if float(np.mean(d_new["damage"][mask])) >= 0.99:
                    break

            # Characteristic length in solver is l_c = dx0
            # Fracture energy per area = integral(sigma d eps) * l_c
            dissipated_Gf_est = work_vol * dx0
            dissipated_energies.append(dissipated_Gf_est)

        # Dissipated energy per area must agree between the two spacings within 15%
        ratio = dissipated_energies[1] / dissipated_energies[0]
        self.assertAlmostEqual(ratio, 1.0, delta=0.15,
                               msg=f"Energy regularization failed: ratio {ratio:.3f} across spacings {spacings}")

    def test_restart_bit_identity(self):
        """Verify that continuing an orthotropic damaged run from restart matches uninterrupted run bit for bit."""
        from warp_sph.restart import RestartWriter

        damage_dict = {
            "XT": 2.0e8, "XC": 4.0e8,
            "YT": 1.0e8, "YC": 2.0e8,
            "ZT": 5.0e7,
            "S12": 8.0e7, "S23": 6.0e7, "S31": 6.0e7,
            "Gf": 5.0e3,
            "criterion": 1.0,  # Hashin
        }

        dx0 = 0.01
        lower = (-0.03, -0.03, -0.03)
        size = (0.06, 0.06, 0.06)

        with tempfile.TemporaryDirectory() as tmpdir:
            restart_path = f"{tmpdir}/restart.nc"

            L_mat = np.zeros((3, 3), dtype=np.float32)
            L_mat[0, 0] = 50.0
            L_mat[1, 1] = -20.0
            L_mat[0, 1] = 30.0

            # 1. Uninterrupted run for 20 steps
            s_full = make_orthotropic_solver(
                lower=lower, size=size, dx0=dx0, dim_mode=0,
                density0=2000.0,
                E1=1.0e11, E2=5.0e10, E3=2.0e10,
                nu12=0.2, nu23=0.2, nu31=0.2,
                G12=2.0e10, G23=1.0e10, G31=1.0e10,
                damage_dict=damage_dict,
            )

            for _ in range(20):
                impose_linear_velocity(s_full, L_mat)
                s_full.step()

            d_full = s_full.dump()

            # 2. Run for 10 steps, write restart
            s_part = make_orthotropic_solver(
                lower=lower, size=size, dx0=dx0, dim_mode=0,
                density0=2000.0,
                E1=1.0e11, E2=5.0e10, E3=2.0e10,
                nu12=0.2, nu23=0.2, nu31=0.2,
                G12=2.0e10, G23=1.0e10, G31=1.0e10,
                damage_dict=damage_dict,
            )
            for _ in range(10):
                impose_linear_velocity(s_part, L_mat)
                s_part.step()

            writer = RestartWriter(restart_path, s_part)
            writer.write()
            writer.close()

            # 3. Create fresh solver, load restart at frame 0 (step 10), run remaining 10 steps
            s_cont = make_orthotropic_solver(
                lower=lower, size=size, dx0=dx0, dim_mode=0,
                density0=2000.0,
                E1=1.0e11, E2=5.0e10, E3=2.0e10,
                nu12=0.2, nu23=0.2, nu31=0.2,
                G12=2.0e10, G23=1.0e10, G31=1.0e10,
                damage_dict=damage_dict,
            )
            s_cont.load_restart(restart_path, frame=-1)
            for _ in range(10):
                impose_linear_velocity(s_cont, L_mat)
                s_cont.step()

            d_cont = s_cont.dump()

            # Verify bit-for-bit equality
            np.testing.assert_array_equal(d_cont["position"], d_full["position"])
            np.testing.assert_array_equal(d_cont["velocity"], d_full["velocity"])
            np.testing.assert_array_equal(d_cont["pressure"], d_full["pressure"])
            np.testing.assert_array_equal(d_cont["p_c"], d_full["p_c"])
            np.testing.assert_array_equal(d_cont["damage"], d_full["damage"])
            np.testing.assert_array_equal(d_cont["ortho_damage"], d_full["ortho_damage"])
            np.testing.assert_array_equal(d_cont["mat_frame"], d_full["mat_frame"])


if __name__ == "__main__":
    unittest.main()
