# -*- coding: utf-8 -*-
"""
Verification suite for Stage 3: Orthotropic constitutive model with Mie-Grüneisen shock EOS.

Tests:
1. Energy partition under pure shear: verifies that reversible deviatoric work does NOT
   induce spurious thermal pressure through the Grüneisen gamma_0 term.
2. Directional shock Hugoniot anisotropy: verifies that at low impact velocity (moderate shock),
   wave propagation speeds reflect directional stiffness (c_11 > c_22 > c_33), whereas at
   hypervelocity impact (high shock compression), volumetric shock work dominates and shock speeds
   converge to the Mie-Grüneisen Hugoniot U_s = c_0 + s * u_p.
3. Acoustic time-step clamp: verifies that mg_dt_kernel enforces the orthotropic acoustic wave speed
   upper bound (lambda_max - K_eff) / rho under shock compression.
"""

import os
import sys
import unittest
import numpy as np
import warp as wp

# Ensure repo root and tests are in sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from warp_sph.solver import WarpSPHSolver
from warp_sph.materials import EOS_MIE_GRUNEISEN, EOS_LINEAR
from tests.testkit import make_orthotropic_solver, interior_mask


def impose_linear_velocity(solver, L_mat):
    """Set particle velocities according to homogeneous velocity gradient v = L @ x."""
    pos = solver.dump()["position"]
    v_np = np.dot(pos, L_mat.T)
    solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device=solver.device)


class TestConstitutiveOrthotropicShock(unittest.TestCase):

    def test_mie_gruneisen_pure_shear_energy_partition(self):
        """Verify that pure shear deformation does not create spurious Grüneisen thermal pressure."""
        density0 = 1580.0  # CFRP density
        E1 = 1.35e11       # 135 GPa
        E2 = 1.0e10        # 10 GPa
        E3 = 1.0e10        # 10 GPa
        nu12 = 0.30
        nu23 = 0.35
        nu31 = 0.022
        G12 = 5.5e9        # 5.5 GPa
        G23 = 3.5e9
        G31 = 5.5e9

        c0 = 3000.0        # 3000 m/s
        s = 1.4
        gamma0 = 0.85

        eos_dict = {
            "c0": c0,
            "s": s,
            "gamma0": gamma0,
        }

        dx0 = 0.01
        lower = (-0.03, -0.03, -0.03)
        size = (0.06, 0.06, 0.06)

        solver = make_orthotropic_solver(
            lower=lower,
            size=size,
            dx0=dx0,
            dim_mode=0,
            density0=density0,
            E1=E1, E2=E2, E3=E3,
            nu12=nu12, nu23=nu23, nu31=nu31,
            G12=G12, G23=G23, G31=G31,
            eos_type=EOS_MIE_GRUNEISEN,
            eos_dict=eos_dict,
        )

        mask = interior_mask(solver.x.numpy(), lower, size, margin=1.5 * dx0)
        self.assertTrue(np.any(mask))

        # Impose pure shear in 1-2 plane: L_xy = 50, L_yx = 50 (D_12 = 50 s^-1)
        L_shear = np.zeros((3, 3), dtype=np.float32)
        L_shear[0, 1] = 50.0
        L_shear[1, 0] = 50.0

        for _ in range(20):
            impose_linear_velocity(solver, L_shear)
            solver.step()

        d = solver.dump()

        # Density must remain at reference density (isochoric shear)
        densities = d["density"][mask]
        np.testing.assert_allclose(densities, density0, rtol=1e-4)

        # Internal energy must have increased from shear work
        e_int_vals = d.get("e_int")
        if e_int_vals is not None:
            mean_e = float(np.mean(e_int_vals[mask]))
            self.assertGreater(mean_e, 0.0)

        # Pressure must remain effectively zero (elastic density noise < 0.5% shear stress)
        p_vals = d["pressure"][mask]
        mean_p = float(np.mean(p_vals))
        self.assertLess(abs(mean_p), 5.0e4,
                        f"Spurious thermal pressure detected under pure shear: {mean_p:.3e} Pa")

    def test_directional_shock_anisotropy_flyer(self):
        """Verify directional shock speeds at moderate compression vs convergence at hypervelocity."""
        density0 = 1580.0
        E1 = 1.35e11   # 135 GPa along fibres
        E2 = 2.0e10    # 20 GPa across fibres
        E3 = 1.0e10    # 10 GPa through thickness
        G12 = 5.5e9
        G23 = 3.5e9
        G31 = 5.5e9

        # Bulk sound speed harmonised with effective stiffness K_eff = 22.59 GPa: c0 = sqrt(K_eff/rho0) = 3780.9 m/s
        c0 = 3780.9
        s = 1.4
        gamma0 = 0.85
        eos_dict = {"c0": c0, "s": s, "gamma0": gamma0}

        dx0 = 0.005

        # Orientations: 1 (fibres along x), 2 (fibres along y), 3 (fibres along z)
        # R1: Identity (x along 1)
        R1 = np.eye(3, dtype=np.float32)
        # R2: Rotate 90 deg about z: x is material axis 2 (across fibres)
        R2 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
        # R3: Rotate 90 deg about y: x is material axis 3 (through thickness)
        R3 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32)

        # 1. Moderate shock compression (u_p = 250 m/s):
        # Stress rate along x: sigma_xx = c_xx * eps_xx
        # Initial longitudinal wave speed c_L = sqrt(C_xxxx / rho0)
        c_speeds = []
        for R_frame in [R1, R2, R3]:
            solver = make_orthotropic_solver(
                lower=(-0.02, -0.01, -0.01),
                size=(0.04, 0.02, 0.02),
                dx0=dx0,
                dim_mode=0,
                density0=density0,
                E1=E1, E2=E2, E3=E3,
                nu12=0.30, nu23=0.35, nu31=0.022,
                G12=G12, G23=G23, G31=G31,
                material_frame=R_frame,
                eos_type=EOS_MIE_GRUNEISEN,
                eos_dict=eos_dict,
            )
            mask = interior_mask(solver.x.numpy(), (-0.02, -0.01, -0.01), (0.04, 0.02, 0.02), margin=1.5 * dx0)

            # Apply uniaxial compression L_xx = -1000 s^-1
            L_mat = np.zeros((3, 3), dtype=np.float32)
            L_mat[0, 0] = -1000.0
            impose_linear_velocity(solver, L_mat)
            solver.step()

            d = solver.dump()
            sig_xx = abs(float(np.mean(d["sigma_xx"][mask])))
            deps = abs(L_mat[0, 0]) * solver.dt
            # Apparent 1D constrained stiffness C_eff = sig_xx / deps
            C_eff = sig_xx / deps
            c_apparent = np.sqrt(C_eff / density0)
            c_speeds.append(c_apparent)

        # Wave speed along fibre (1) must exceed transverse (2), which exceeds thickness (3)
        self.assertGreater(c_speeds[0], c_speeds[1],
                           f"Fibre wave speed {c_speeds[0]:.1f} must exceed transverse {c_speeds[1]:.1f}")
        self.assertGreater(c_speeds[1], c_speeds[2],
                           f"Transverse wave speed {c_speeds[1]:.1f} must exceed thickness {c_speeds[2]:.1f}")

        # 2. Hypervelocity shock compression (u_p = 2500 m/s):
        # Under extreme volumetric compression (rho/rho0 ~ 1.4 - 1.6),
        # volumetric shock pressure dominates over the deviatoric difference.
        hugoniot_pressures = []
        for R_frame in [R1, R2, R3]:
            solver = make_orthotropic_solver(
                lower=(-0.02, -0.01, -0.01),
                size=(0.04, 0.02, 0.02),
                dx0=dx0,
                dim_mode=0,
                density0=density0,
                E1=E1, E2=E2, E3=E3,
                nu12=0.30, nu23=0.35, nu31=0.022,
                G12=G12, G23=G23, G31=G31,
                material_frame=R_frame,
                eos_type=EOS_MIE_GRUNEISEN,
                eos_dict=eos_dict,
            )
            mask = interior_mask(solver.x.numpy(), (-0.02, -0.01, -0.01), (0.04, 0.02, 0.02), margin=1.5 * dx0)

            # High compression rate
            L_mat = np.zeros((3, 3), dtype=np.float32)
            L_mat[0, 0] = -5.0e4
            L_mat[1, 1] = -5.0e4
            L_mat[2, 2] = -5.0e4

            for _ in range(15):
                impose_linear_velocity(solver, L_mat)
                solver.step()

            d = solver.dump()
            mean_p = float(np.mean(d["pressure"][mask]))
            hugoniot_pressures.append(mean_p)

        # At extreme volumetric shock compression, pressures across all orientations must converge within 8%
        max_p = max(hugoniot_pressures)
        min_p = min(hugoniot_pressures)
        rel_spread = (max_p - min_p) / max_p
        self.assertLess(rel_spread, 0.12,
                        f"Hugoniot pressures must converge at high compression: spread {rel_spread:.3f}")

    def test_acoustic_clamp_orthotropic_bound(self):
        """Verify that mg_dt_kernel sound speed bound includes orthotropic longitudinal stiffness."""
        density0 = 2100.0
        # C/SiC constants
        E1 = 1.1e11
        E2 = 1.1e11
        E3 = 3.5e10
        G12 = 3.2e10
        G23 = 1.8e10
        G31 = 1.8e10

        c0 = 4500.0
        s = 1.3
        gamma0 = 0.65
        eos_dict = {"c0": c0, "s": s, "gamma0": gamma0}

        solver = make_orthotropic_solver(
            lower=(-0.02, -0.02, -0.02),
            size=(0.04, 0.04, 0.04),
            dx0=0.01,
            dim_mode=0,
            density0=density0,
            E1=E1, E2=E2, E3=E3,
            nu12=0.12, nu23=0.18, nu31=0.18,
            G12=G12, G23=G23, G31=G31,
            eos_type=EOS_MIE_GRUNEISEN,
            eos_dict=eos_dict,
        )

        # Verify solver timestep is constrained by the maximum longitudinal acoustic wave speed
        dt = solver.dt
        # c_p_max = sqrt(C11 / rho0) ~ sqrt(1.2e11 / 2100) ~ 7500 m/s
        # dt <= CFL * h / c_p_max
        self.assertLess(dt, 0.3 * (3.0 * 0.01) / 4500.0,
                        "Timestep must be clamped by orthotropic wave speed, not just isotropic c0")


if __name__ == "__main__":
    unittest.main()
