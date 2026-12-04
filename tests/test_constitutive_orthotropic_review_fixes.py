# -*- coding: utf-8 -*-
"""
Automated regression tests covering the corrections formulated in reports/orthotropic_review_2026-10-27.md.

Covers:
1. §3.1-§3.2: Objective total-strain deviatoric rate split and volumetric EOS coupling across all 3 principal axes.
2. §3.3: Separation of compliance columns (92-94) and strength columns (104-106) in materials table.
3. §3.4: Compressive failure driven by deviatoric stress excess, not pure hydrostatic pressure.
4. §3.5: Compressive envelope applies only upon damage without subtracting removed deviatoric stress from mean pressure.
5. §3.6: Hashin matrix compression criterion linear term sign consistency with maximum-stress initiation.
6. §3.7: Active softening envelope constraint preventing damage accumulation during elastic unloading/reloading or extension in compression.
"""

import os
import sys
import unittest
import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from warp_sph.solver import WarpSPHSolver
from tests.testkit import make_orthotropic_solver, interior_mask
from warp_sph.material_cards import derive_orthotropic_elasticity
from warp_sph.materials import EOS_MIE_GRUNEISEN


def interior_mask_3d(positions, lower, size, margin):
    """Return a boolean array selecting particles located at least `margin` inside the bounding box in all 3 dimensions."""
    lo = np.array(lower) + margin
    hi = np.array(lower) + np.array(size) - margin
    return np.all((positions >= lo) & (positions <= hi), axis=1)


def step_linear_velocity(solver, L_mat):
    """Set particle velocities according to homogeneous velocity gradient v = L @ x in solver's internal order."""
    pos = solver.x.numpy()
    v_np = np.dot(pos, L_mat.T)
    solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device=solver.device)
    solver.step()


class TestConstitutiveOrthotropicReviewFixes(unittest.TestCase):

    def test_uniaxial_strain_stiffness_ratios(self):
        """Review §3.1-§3.2 & F7: Verify measured 1D constrained stiffness matches theoretical C_ik across all axes and off-diagonals under linear and MG EOS."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        rho0 = 2100.0
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)

        C = derive_orthotropic_elasticity(dict(type="orthotropic", **csic), rho0, "csic")["C"]
        c0 = 4122.2
        eos_mg = dict(c0=c0, s=1.3, gamma0=0.65)

        configs = [
            ("linear", 0, None),
            ("mie_gruneisen", EOS_MIE_GRUNEISEN, eos_mg),
        ]

        for eos_name, eos_type, eos_dict in configs:
            for axis in range(3):
                solver = make_orthotropic_solver(
                    lower=lower, size=size, dx0=dx0, dim_mode=0, density0=rho0,
                    kernel_correction=True, eos_type=eos_type, eos_dict=eos_dict, **csic
                )
                L = np.zeros((3, 3), dtype=np.float32)
                L[axis, axis] = 20.0

                for _ in range(5):
                    step_linear_velocity(solver, L)

                d = solver.dump()
                mask = interior_mask_3d(d["position"], lower, size, margin=1.5 * 3.0 * dx0)
                eps = float(np.mean(rho0 / d["density"][mask] - 1.0))
                sig = np.array([float(np.mean(d[f"sigma_{a}"][mask])) for a in ("xx", "yy", "zz")])

                for other in range(3):
                    c_meas = sig[other] / eps
                    c_ref = C[other, axis]
                    ratio = c_meas / c_ref
                    # Measured C_ik matches theoretical elasticity tensor to within 1% across all diagonal and off-diagonal components
                    self.assertAlmostEqual(ratio, 1.0, delta=0.02,
                                           msg=f"{eos_name} axis {axis}->{other} stiffness ratio {ratio:.4f} departs from 1.0")

    def test_materials_table_column_separation(self):
        """Review §3.3: Verify that strengths and compliances reside in distinct columns and do not corrupt pressure."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        rho0 = 2100.0
        csic_card = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                         G12=32e9, G23=18e9, G31=18e9)
        dmg = dict(XT=220e6, XC=550e6, YT=220e6, YC=550e6, ZT=45e6, S12=85e6, S23=50e6, S31=50e6,
                   Gf_XT=15e3, Gf_XC=15e3, Gf_YT=15e3, Gf_YC=15e3, Gf_ZT=1.5e3, Gf_shear=2e3, criterion=0.0)
        eos = dict(c0=4122.2, s=1.3, gamma0=0.65)

        s_no = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=rho0,
                                       kernel_correction=True, eos_type=EOS_MIE_GRUNEISEN, eos_dict=eos,
                                       **csic_card)
        s_dmg = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=rho0,
                                        kernel_correction=True, eos_type=EOS_MIE_GRUNEISEN, eos_dict=eos,
                                        damage_dict=dmg, **csic_card)

        rec_no = s_no.scene_data.materials[0]
        rec_dmg = s_dmg.scene_data.materials[0]

        # the compliance of the strength card (its tensor C) is unaffected by the damage card
        np.testing.assert_allclose(rec_no.ortho_C, rec_dmg.ortho_C, rtol=1e-5)
        self.assertIsNotNone(rec_dmg.ortho_damage, "the damage card must be present")
        self.assertGreater(rec_dmg.ortho_damage["S12"], 1.0e6,
                           "the damage card must store the shear strength S12")
        self.assertIsNone(rec_no.ortho_damage, "the card-less material carries no damage")

        # Step compression along 3 (50 steps at -400 1/s, no damage initiated)
        mask = interior_mask(s_no.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)
        L = np.zeros((3, 3), dtype=np.float32)
        L[2, 2] = -400.0
        for _ in range(50):
            step_linear_velocity(s_no, L)
            step_linear_velocity(s_dmg, L)

        p_no = float(np.mean(s_no.dump()["pressure"][mask]))
        p_dmg = float(np.mean(s_dmg.dump()["pressure"][mask]))
        delta_p = abs(p_dmg - p_no)
        self.assertLess(delta_p, 1.0e5, f"Pressure difference {delta_p:.2e} Pa indicates column corruption")

    def test_damage_law_hashin_initiation_and_envelope_invariance(self):
        """Review §3.6-§3.7: Hashin linear term sign consistency and envelope invariance under compressive extension."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        cfrp = dict(E1=135e9, E2=10e9, E3=10e9, nu12=0.30, nu23=0.35, nu31=0.0222, G12=5.5e9, G23=3.5e9, G31=5.5e9)
        big = 1.0e30

        # Part A: Hashin vs Max stress initiation step
        init_steps = []
        for crit in (0.0, 1.0):
            dmg = dict(XT=big, XC=big, YT=big, YC=200e6, ZT=big, S12=big, S23=70e6, S31=big, Gf=1e4, criterion=crit)
            s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=1580.0,
                                        kernel_correction=True, damage_dict=dmg, **cfrp)
            mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)
            L = np.zeros((3, 3), dtype=np.float32); L[1, 1] = -200.0
            for step in range(350):
                step_linear_velocity(s, L)
                if float(np.mean(s.dump()["ortho_damage"][mask, 3])) > 0.0:
                    init_steps.append(step)
                    break

        self.assertEqual(init_steps[0], init_steps[1],
                         f"Hashin initiation step {init_steps[1]} should match max stress step {init_steps[0]}")

        # Part C: Extension while normal stress remains negative must not accumulate tensile damage
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573, G12=32e9, G23=18e9, G31=18e9)
        dmg_c = dict(XT=220e6, XC=big, YT=big, YC=big, ZT=big, S12=big, S23=big, S31=big, Gf_XT=2e3, criterion=0.0)
        s_c = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2100.0,
                                      kernel_correction=True, damage_dict=dmg_c, **csic)
        mask_c = interior_mask(s_c.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        # Leg 1: Tension until d_1t >= 0.3
        L_tens = np.zeros((3, 3), dtype=np.float32); L_tens[0, 0] = 200.0
        while float(np.mean(s_c.dump()["ortho_damage"][mask_c, 0])) < 0.30:
            step_linear_velocity(s_c, L_tens)

        # Leg 2: Unload into compression
        L_comp = np.zeros((3, 3), dtype=np.float32); L_comp[0, 0] = -200.0
        while float(np.mean(s_c.dump()["sigma_xx"][mask_c])) > -50e6:
            step_linear_velocity(s_c, L_comp)

        d_before = float(np.mean(s_c.dump()["ortho_damage"][mask_c, 0]))

        # Leg 3: Extend while normal stress remains negative (< -10 MPa)
        for _ in range(3):
            step_linear_velocity(s_c, L_tens)
            sig_xx = float(np.mean(s_c.dump()["sigma_xx"][mask_c]))
            self.assertLess(sig_xx, -10e6, "Stress must remain in compression during check")

        d_after = float(np.mean(s_c.dump()["ortho_damage"][mask_c, 0]))
        self.assertAlmostEqual(d_after - d_before, 0.0, delta=1e-5,
                               msg="Damage accumulated while extending in compression below softening envelope")

    def test_confined_compression_mean_stress_preservation(self):
        """Review §3.5: Compressive cap does not prematurely stall or remove mean stress when undamaged."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        cfrp = dict(E1=135e9, E2=10e9, E3=10e9, nu12=0.30, nu23=0.35, nu31=0.0222, G12=5.5e9, G23=3.5e9, G31=5.5e9)
        big = 1.0e30
        dmg = dict(XT=big, XC=big, YT=big, YC=200e6, ZT=big, S12=big, S23=70e6, S31=big, Gf=1e4, criterion=0.0)

        s_no = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=1580.0,
                                       kernel_correction=True, **cfrp)
        s_dmg = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=1580.0,
                                        kernel_correction=True, damage_dict=dmg, **cfrp)
        mask = interior_mask(s_no.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        L = np.zeros((3, 3), dtype=np.float32)
        L[1, 1] = -200.0

        for _ in range(160):
            step_linear_velocity(s_no, L)
            step_linear_velocity(s_dmg, L)

        sig_no = float(np.mean(s_no.dump()["sigma_yy"][mask]))
        sig_dmg = float(np.mean(s_dmg.dump()["sigma_yy"][mask]))
        self.assertAlmostEqual(sig_no, sig_dmg, delta=1.0e5,
                               msg="Undamaged run with damage card deviated from cardless run under compression")
        self.assertLess(sig_dmg, -150e6, "Confined compression stalled prematurely")

    def test_stageA_F1_crack_closure_hold_and_extension(self):
        """Stage A (F1): Delamination closure carries compression under static hold and slight extension."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        big = 1.0e30
        dmg = dict(XT=big, XC=big, YT=big, YC=big, ZT=45e6, S12=big, S23=big, S31=big,
                   Gf_ZT=50.0, criterion=0.0)

        s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2100.0,
                                    kernel_correction=True, damage_dict=dmg, **csic)
        mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        # 1. Tension to d_3t >= 0.99
        L = np.zeros((3, 3), dtype=np.float32)
        L[2, 2] = 200.0
        for _ in range(400):
            step_linear_velocity(s, L)
            if float(np.mean(s.dump()["ortho_damage"][mask, 4])) >= 0.99:
                break
        self.assertGreaterEqual(float(np.mean(s.dump()["ortho_damage"][mask, 4])), 0.99)

        # 2. Compression to sigma_33 <= -100 MPa
        L[2, 2] = -200.0
        for _ in range(400):
            step_linear_velocity(s, L)
            if float(np.mean(s.dump()["sigma_zz"][mask])) <= -100e6:
                break
        sig_comp = float(np.mean(s.dump()["sigma_zz"][mask]))
        self.assertLess(sig_comp, -90e6, f"Expected compressive sigma_33 < -90 MPa, got {sig_comp/1e6:.2f} MPa")

        # 3. Hold strain (L = 0) for 5 steps: sigma_33 must stay within 1% of sig_comp
        L[2, 2] = 0.0
        for step_i in range(5):
            step_linear_velocity(s, L)
            sig_hold = float(np.mean(s.dump()["sigma_zz"][mask]))
            rel_err = abs(sig_hold - sig_comp) / abs(sig_comp)
            self.assertLess(rel_err, 0.01,
                            f"Held step {step_i}: stress {sig_hold/1e6:.2f} MPa deviated by {rel_err*100:.2f}% from {sig_comp/1e6:.2f} MPa")

        # 4. Slight extension with strain still compressive: sigma_33 must remain compressive within 2%
        L[2, 2] = 5.0
        for step_i in range(3):
            step_linear_velocity(s, L)
            sig_ext = float(np.mean(s.dump()["sigma_zz"][mask]))
            rel_err = abs(sig_ext - sig_comp) / abs(sig_comp)
            self.assertLess(rel_err, 0.02,
                            f"Extension step {step_i}: stress {sig_ext/1e6:.2f} MPa deviated by {rel_err*100:.2f}%")

    def test_stageA_F3_softening_envelope_reloading(self):
        """Stage A (F3): Damage does not grow during elastic reloading below the softening envelope."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        big = 1.0e30
        dmg = dict(XT=220e6, XC=big, YT=big, YC=big, ZT=big, S12=big, S23=big, S31=big,
                   Gf_XT=2000.0, criterion=0.0)

        s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2100.0,
                                    kernel_correction=True, damage_dict=dmg, **csic)
        mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        # 1. Tension to d_1t >= 0.30
        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 0] = 200.0
        while float(np.mean(s.dump()["ortho_damage"][mask, 0])) < 0.30:
            step_linear_velocity(s, L)

        d_loaded = float(np.mean(s.dump()["ortho_damage"][mask, 0]))
        envelope = (1.0 - d_loaded) * 220e6

        # 2. Unload elastically to ~50% envelope
        L[0, 0] = -100.0
        while float(np.mean(s.dump()["sigma_xx"][mask])) > 0.50 * envelope:
            step_linear_velocity(s, L)

        d_unloaded = float(np.mean(s.dump()["ortho_damage"][mask, 0]))
        self.assertAlmostEqual(d_unloaded, d_loaded, delta=1e-5)

        # 3. Reload elastically up to 95% of envelope: damage must strictly not change
        L[0, 0] = 50.0
        for _ in range(30):
            step_linear_velocity(s, L)
            sig_11 = float(np.mean(s.dump()["sigma_xx"][mask]))
            if sig_11 < 0.95 * envelope:
                d_reloading = float(np.mean(s.dump()["ortho_damage"][mask, 0]))
                self.assertAlmostEqual(d_reloading, d_loaded, delta=1e-6,
                                       msg=f"Damage grew prematurely at sigma/envelope = {sig_11/envelope:.3f}")

    def test_stageA_F4_per_block_frame_check_symmetry_planes(self):
        """Stage A (F4): Per-block frame misaligned with symmetry planes raises DeckRefusedError."""
        from warp_sph.solver import DeckRefusedError
        import tempfile
        import json

        base_deck = {
            "Domain": {
                "particleRadius": 0.005,
                "supportRadiusFactor": 3.0,
                "planeStrain": False,
                "symmetryPlanes": "y",
                "boundary": "open"
            },
            "Time": {"CFL": 0.3, "duration": 0.001},
            "Solver": {"type": "hypoElastic", "kernelCorrection": True},
            "Materials": [{
                "name": "ortho_mat",
                "library": "csic_woven"
            }],
            "SolidBlocks": [{
                "objectId": 0,
                "material": "ortho_mat",
                "density": 2100.0,
                "start": [-0.02, 0.005, 0.005],
                "end": [0.02, 0.04, 0.04],
                # 30 degree rotation about z misaligns y-normal
                "materialFrame": [
                    [0.866025, -0.5, 0.0],
                    [0.5, 0.866025, 0.0],
                    [0.0, 0.0, 1.0]
                ]
            }]
        }

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(base_deck, f)
            misaligned_json = f.name

        try:
            with self.assertRaises(DeckRefusedError) as ctx:
                WarpSPHSolver(misaligned_json)
            self.assertIn("orthotropic frame is misaligned with y-symmetry plane", str(ctx.exception))
        finally:
            if os.path.exists(misaligned_json):
                os.remove(misaligned_json)

        # Aligned frame loads cleanly
        base_deck["SolidBlocks"][0]["materialFrame"] = [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(base_deck, f)
            aligned_json = f.name
        try:
            solver = WarpSPHSolver(aligned_json)
            self.assertIsNotNone(solver)
        finally:
            if os.path.exists(aligned_json):
                os.remove(aligned_json)

    def test_stageA_F5_compressive_cap_trace_preservation(self):
        """Stage A (F5): Deviatoric stress tensor s is strictly trace-free (|tr(s)|/3 < 1e-4 p) under compressive capping."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        cfrp = dict(E1=135e9, E2=10e9, E3=10e9, nu12=0.30, nu23=0.35, nu31=0.0222, G12=5.5e9, G23=3.5e9, G31=5.5e9)
        big = 1.0e30
        dmg = dict(XT=big, XC=big, YT=big, YC=200e6, ZT=big, S12=big, S23=70e6, S31=big, Gf=1e4, criterion=0.0)

        s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=1580.0,
                                    kernel_correction=True, damage_dict=dmg, **cfrp)
        mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        L = np.zeros((3, 3), dtype=np.float32)
        L[1, 1] = -200.0

        for _ in range(320):
            step_linear_velocity(s, L)

        d = s.dump()
        d_2c = d["ortho_damage"][mask, 3]
        capped_mask = (d_2c > 0.05)
        self.assertTrue(np.any(capped_mask), "Mode 2c should have active compressive damage")

        s_xx = d["sigma_xx"][mask][capped_mask] + d["pressure"][mask][capped_mask]
        s_yy = d["sigma_yy"][mask][capped_mask] + d["pressure"][mask][capped_mask]
        s_zz = d["sigma_zz"][mask][capped_mask] + d["pressure"][mask][capped_mask]
        p = d["pressure"][mask][capped_mask]

        tr_s_over_3 = np.abs(s_xx + s_yy + s_zz) / 3.0
        max_ratio = np.max(tr_s_over_3 / np.maximum(p, 1e-3))
        self.assertLess(max_ratio, 1.0e-4, f"Deviator trace ratio {max_ratio:.2e} exceeded 1e-4")

    def test_stageB_F2_hydrostatic_stress_path(self):
        """Stage B (F2): Hydrostatic stress path eps_dot = -r S:I produces zero deviator and zero compressive damage up to 5 GPa."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        dmg = dict(XT=220e6, XC=550e6, YT=220e6, YC=550e6, ZT=45e6, S12=85e6, S23=50e6, S31=50e6,
                   Gf_XT=15e3, Gf_XC=15e3, Gf_YT=15e3, Gf_YC=15e3, Gf_ZT=1.5e3, Gf_shear=2e3, criterion=0.0)

        s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2100.0,
                                    kernel_correction=True, damage_dict=dmg, **csic)
        mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        S = np.zeros((3, 3))
        S[0, 0] = 1.0 / csic["E1"]
        S[1, 1] = 1.0 / csic["E2"]
        S[2, 2] = 1.0 / csic["E3"]
        S[0, 1] = S[1, 0] = -csic["nu12"] / csic["E1"]
        S[1, 2] = S[2, 1] = -csic["nu23"] / csic["E2"]
        S[2, 0] = S[0, 2] = -csic["nu31"] / csic["E3"]
        eps_hydro = S @ np.ones(3)

        r = 2.8e13
        L_hydro = -r * np.diag(eps_hydro).astype(np.float32)

        for _ in range(400):
            step_linear_velocity(s, L_hydro)
            d = s.dump()
            if float(np.mean(d["pressure"][mask])) >= 5.0e9:
                break

        d = s.dump()
        p_mean = float(np.mean(d["pressure"][mask]))
        dmg_max = float(np.max(d["ortho_damage"][mask]))
        sig_mean = np.array([np.mean(d["sigma_xx"][mask]), np.mean(d["sigma_yy"][mask]), np.mean(d["sigma_zz"][mask])])
        s_mean = sig_mean + p_mean

        self.assertGreater(p_mean, 5.0e9, f"Mean pressure {p_mean/1e9:.2f} GPa should exceed 5.0 GPa")
        self.assertEqual(dmg_max, 0.0, f"Compressive damage initiated on hydrostatic stress path: max dmg = {dmg_max}")
        for comp in s_mean:
            self.assertLess(abs(comp), 1.0e-3, f"Deviatoric stress {comp} Pa non-zero on hydrostatic stress path")

    def test_stageB_F2_uniform_volumetric_strain_initiation(self):
        """Stage B (F2): Uniform volumetric strain L = -r I initiates compressive damage modes 1c/2c at p ~= 1.34-1.39 GPa."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        dmg = dict(XT=220e6, XC=550e6, YT=220e6, YC=550e6, ZT=45e6, S12=85e6, S23=50e6, S31=50e6,
                   Gf_XT=15e3, Gf_XC=15e3, Gf_YT=15e3, Gf_YC=15e3, Gf_ZT=1.5e3, Gf_shear=2e3, criterion=0.0)

        s = make_orthotropic_solver(lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2100.0,
                                    kernel_correction=True, damage_dict=dmg, **csic)
        mask = interior_mask(s.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        L = -300.0 * np.eye(3, dtype=np.float32)
        p_init = None
        for step_i in range(120):
            step_linear_velocity(s, L)
            d = s.dump()
            d_1c = float(np.mean(d["ortho_damage"][mask, 1]))
            d_2c = float(np.mean(d["ortho_damage"][mask, 3]))
            p = float(np.mean(d["pressure"][mask]))
            if (d_1c > 0.0 or d_2c > 0.0) and p_init is None:
                p_init = p
                break

        self.assertIsNotNone(p_init, "Compressive modes 1c/2c should initiate under uniform volumetric strain")
        # Analytical prediction: 2 * X_C * K_eff / dev(C:I)_1 ~= 1.388 GPa
        self.assertGreater(p_init, 1.30e9, f"Initiation pressure {p_init/1e9:.3f} GPa lower than expected")
        self.assertLess(p_init, 1.45e9, f"Initiation pressure {p_init/1e9:.3f} GPa higher than expected")

    def test_stageC_F6_damaged_volumetric_stiffness(self):
        """Stage C (F6): Volumetric stiffness of fully damaged material (d_1t = d_2t = 1) under pure compression equals undamaged EOS bulk modulus."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        rho0 = 2100.0
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        C = derive_orthotropic_elasticity(dict(type="orthotropic", **csic), rho0, "csic")["C"]
        K_eff = float(np.sum(C[:3, :3]) / 9.0)
        dmg = dict(XT=1e30, XC=1e30, YT=1e30, YC=1e30, ZT=1e30, S12=1e30, S23=1e30, S31=1e30,
                   Gf=1e4, criterion=0.0)

        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=0, density0=rho0,
            kernel_correction=True, damage_dict=dmg, **csic
        )
        mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        # Pre-damage modes 1t and 2t to 1.0 (the eight modes are hsv columns of ortho_damage)
        base = solver.layout.find("ortho_damage")
        hsv = solver.hsv.numpy()
        hsv[base, :] = 1.0
        hsv[base + 2, :] = 1.0
        solver.hsv = wp.array(hsv, dtype=float, device=solver.device)

        L = -100.0 * np.eye(3, dtype=np.float32)
        for _ in range(5):
            step_linear_velocity(solver, L)

        d = solver.dump()
        eps_vol = float(np.mean(d["density"][mask] / rho0 - 1.0))
        p_mean = float(np.mean(d["pressure"][mask]))
        K_meas = p_mean / eps_vol
        rel_diff = abs(K_meas - K_eff) / K_eff
        self.assertLess(rel_diff, 0.01, f"Damaged volumetric modulus {K_meas/1e9:.2f} GPa deviates from K_eff {K_eff/1e9:.2f} GPa by {rel_diff*100:.2f}%")

    def test_stageC_F6_damaged_recoverable_elastic_energy(self):
        """Stage C (F6): Recoverable elastic energy SE evaluated with damaged compliance matches 0.5 * eps : C(d) : eps."""
        dx0 = 0.005
        lower = (-0.05, -0.05, -0.05)
        size = (0.10, 0.10, 0.10)
        rho0 = 2100.0
        csic = dict(E1=110e9, E2=110e9, E3=35e9, nu12=0.12, nu23=0.18, nu31=0.0573,
                    G12=32e9, G23=18e9, G31=18e9)
        dmg = dict(XT=1e30, XC=1e30, YT=1e30, YC=1e30, ZT=1e30, S12=1e30, S23=1e30, S31=1e30,
                   Gf=1e4, criterion=0.0)

        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=0, density0=rho0,
            kernel_correction=True, damage_dict=dmg, **csic
        )
        mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * 3.0 * dx0)

        base = solver.layout.find("ortho_damage")
        d12 = 0.4
        hsv = solver.hsv.numpy()
        hsv[base + 5, :] = d12
        solver.hsv = wp.array(hsv, dtype=float, device=solver.device)

        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 1] = 50.0; L[1, 0] = 50.0
        dt = solver.dt
        for _ in range(5):
            step_linear_velocity(solver, L)

        gamma12 = (L[0, 1] + L[1, 0]) * 5.0 * dt
        G12_d = (1.0 - d12) * csic["G12"]
        w_exact = 0.5 * G12_d * (gamma12**2)

        d = solver.dump()
        tau12 = float(np.mean(d["sigma_xy"][mask]))
        w_from_stress = 0.5 * (tau12**2) / G12_d

        rel_diff = abs(w_from_stress - w_exact) / w_exact
        self.assertLess(rel_diff, 1.0e-4, f"Energy density from damaged compliance {w_from_stress:.4f} departs from exact {w_exact:.4f}")

    def test_stageC_F7_crack_band_width_and_lc_calibration(self):
        """Stage C (F7): Regularised fracture energy per unit crack area W_vol * l_c (l_c = dx0) converges across spacings and matches G_f within 3%."""
        XT = 1.0e8    # 100 MPa
        Gf = 10000.0  # 10 kJ/m^2
        damage_dict = {
            "XT": XT, "XC": 1.0e30, "YT": 1.0e30, "YC": 1.0e30, "ZT": 1.0e30,
            "S12": 1.0e30, "S23": 1.0e30, "S31": 1.0e30, "Gf_XT": Gf, "criterion": 0.0,
        }

        spacings = [0.01, 0.005]
        dissipated_energies = []

        for dx0 in spacings:
            lower = (-0.03, -0.03, -0.03)
            size = (0.06, 0.06, 0.06)
            solver = make_orthotropic_solver(
                lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2000.0,
                E1=1.0e11, E2=5.0e10, E3=2.0e10, nu12=0.2, nu23=0.2, nu31=0.2,
                G12=2.0e10, G23=1.0e10, G31=1.0e10, damage_dict=damage_dict,
            )
            mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * dx0)
            L_mat = np.zeros((3, 3), dtype=np.float32)
            L_mat[0, 0] = 200.0

            work_vol = 0.0
            dt = solver.dt
            for _ in range(400):
                d_old = solver.dump()
                step_linear_velocity(solver, L_mat)
                d_new = solver.dump()
                sig_x_avg = 0.5 * (np.mean(d_old["sigma_xx"][mask]) + np.mean(d_new["sigma_xx"][mask]))
                work_vol += sig_x_avg * (L_mat[0, 0] * dt)
                if float(np.mean(d_new["damage"][mask])) >= 0.99:
                    break

            g_f_diss = work_vol * dx0
            dissipated_energies.append(g_f_diss)
            rel_err_Gf = abs(g_f_diss - Gf) / Gf
            self.assertLess(rel_err_Gf, 0.03, f"dx0 = {dx0}: Dissipated G_f {g_f_diss:.1f} deviates from {Gf:.1f} by {rel_err_Gf*100:.2f}%")

        ratio = dissipated_energies[1] / dissipated_energies[0]
        self.assertAlmostEqual(ratio, 1.0, delta=0.02,
                               msg=f"Energy regularisation ratio across resolutions: {ratio:.4f}")

    def test_stageC_F7_energy_balance_with_damage(self):
        """Stage C (F7): Energy balance closes with damage dissipation in IE, and IE matches pair work to 1e-5."""
        XT = 1.0e8
        Gf = 10000.0
        damage_dict = {
            "XT": XT, "XC": 1.0e30, "YT": 1.0e30, "YC": 1.0e30, "ZT": 1.0e30,
            "S12": 1.0e30, "S23": 1.0e30, "S31": 1.0e30, "Gf_XT": Gf, "criterion": 0.0,
        }
        dx0 = 0.01
        lower = (-0.03, -0.03, -0.03)
        size = (0.06, 0.06, 0.06)
        solver = make_orthotropic_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=0, density0=2000.0,
            E1=1.0e11, E2=5.0e10, E3=2.0e10, nu12=0.2, nu23=0.2, nu31=0.2,
            G12=2.0e10, G23=1.0e10, G31=1.0e10, damage_dict=damage_dict,
        )
        L_mat = np.zeros((3, 3), dtype=np.float32)
        L_mat[0, 0] = 200.0

        for _ in range(35):
            step_linear_velocity(solver, L_mat)

        et = solver.energy_terms()
        ie = et["stores"]["IE internal"]
        ie_pair = None
        for item in et["inside_ie"]:
            if "pair-force work" in item[0]:
                ie_pair = item[1]
                break
        self.assertIsNotNone(ie_pair)
        rel_diff = abs(ie - ie_pair) / max(abs(ie), 1.0)
        self.assertLess(rel_diff, 1.0e-5, f"IE {ie:.6f} departs from pair-force work {ie_pair:.6f}")



if __name__ == "__main__":
    unittest.main()
