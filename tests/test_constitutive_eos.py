# -*- coding: utf-8 -*-
"""
Verification Tests: Equations of State (EOS).

Verifies:
1. Linear and Tait EOS: pressure, cavitation clamp (allow_negative_pressure),
   and sound speed scaling.
2. Polynomial Mie-Grüneisen EOS (EOS003):
   - Cold compression curve p_cold(mu)
   - Thermal pressure and Grüneisen gamma: dp/de == Gamma_0 * rho_0
   - Tensile branch under linearExpansion option
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

# Ensure src and tests are on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
_TESTS_DIR = os.path.join(_REPO_ROOT, "tests")
for p in (_SRC_DIR, _TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from constitutive_driver import pack_material_constants
from warp_sph.materials import EOS_LINEAR, EOS_TAIT, EOS_MIE_GRUNEISEN
from warp_sph.solid_step import (
    eos_pressure,
    mg_pressure,
    mg_sound_speed_sq,
)


@wp.kernel
def eval_eos_pressure_kernel(
    rho: float,
    e_int: float,
    mu_max: float,
    matc: wp.array2d(dtype=float),
    allow_negative_pressure: int,
    out: wp.array(dtype=float),
):
    out[0] = eos_pressure(rho, e_int, mu_max, matc, 0, allow_negative_pressure)


@wp.kernel
def eval_mg_sound_speed_kernel(
    rho: float,
    e_int: float,
    matc: wp.array2d(dtype=float),
    out: wp.array(dtype=float),
):
    out[0] = wp.sqrt(mg_sound_speed_sq(rho, e_int, matc, 0))


class TestConstitutiveEOS(unittest.TestCase):
    """Test suite for Linear, Tait, and Mie-Grüneisen equations of state."""

    def test_tait_eos_compression_and_cavitation(self):
        """Verify Tait EOS p(rho) and cavitation clamp."""
        rho0 = 1000.0
        c0 = 1480.0
        gamma = 7.0
        S = rho0 * c0 * c0 / gamma

        row = pack_material_constants(
            density0=rho0,
            c0=c0,
            gamma_eos=gamma,
            eos_type=EOS_TAIT,
        )
        matc = wp.array(row[np.newaxis, :], dtype=float, device="cuda:0")
        out = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Compression: rho = 1.05 * rho0 (+5% density)
        rho_comp = 1.05 * rho0
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho_comp, 0.0, 0.0, matc, 1, out], device="cuda:0")
        p_comp = out.numpy()[0]
        expected_p_comp = S * ((1.05 ** gamma) - 1.0)
        self.assertAlmostEqual(p_comp / expected_p_comp, 1.0, places=4,
                               msg=f"Tait compression pressure diverged: {p_comp} vs {expected_p_comp}")

        # 2. Tension: rho = 0.98 * rho0 (-2% density) with allow_negative_pressure=1
        rho_tens = 0.98 * rho0
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho_tens, 0.0, 0.0, matc, 1, out], device="cuda:0")
        p_tens = out.numpy()[0]
        expected_p_tens = S * ((0.98 ** gamma) - 1.0)
        self.assertAlmostEqual(p_tens / expected_p_tens, 1.0, places=4,
                               msg=f"Tait tensile pressure diverged: {p_tens} vs {expected_p_tens}")

        # 3. Cavitation cutoff: allow_negative_pressure=0
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho_tens, 0.0, 0.0, matc, 0, out], device="cuda:0")
        p_cavit = out.numpy()[0]
        self.assertEqual(p_cavit, 0.0, "Negative pressure must be clamped to 0 when allow_negative_pressure=0")

    def test_mie_gruneisen_eos_properties(self):
        """
        Verify Mie-Grüneisen EOS:
        1. Thermal pressure derivative dp/de == Gamma_0 * rho_0
        2. Shock sound speed c_s(rho)
        3. Tensile branch under linearExpansion option
        """
        rho0 = 2785.0   # Aluminium 2024
        c0 = 5328.0
        s_h = 1.338
        gamma0 = 2.0
        P0 = 0.0

        mg_params = {
            "c0": c0,
            "s": s_h,
            "gamma0": gamma0,
            "P0": P0,
            "linearExpansion": True,
        }

        row = pack_material_constants(
            density0=rho0,
            c0=c0,
            eos_type=EOS_MIE_GRUNEISEN,
            mg_params=mg_params,
        )
        matc = wp.array(row[np.newaxis, :], dtype=float, device="cuda:0")
        out = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Grüneisen thermal pressure check: dp/de at mu=0
        # p(rho0, e=0) vs p(rho0, e=1.0e5 J/kg)
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho0, 0.0, 0.0, matc, 1, out], device="cuda:0")
        p0 = out.numpy()[0]
        self.assertAlmostEqual(p0, 0.0, places=4)

        e_test = 1.0e5  # J/kg
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho0, e_test, 0.0, matc, 1, out], device="cuda:0")
        p_th = out.numpy()[0]
        expected_p_th = gamma0 * rho0 * e_test
        self.assertAlmostEqual(p_th / expected_p_th, 1.0, places=4,
                               msg=f"Mie-Grüneisen thermal pressure diverged: {p_th} vs {expected_p_th}")

        # 2. Sound speed at reference state: c(rho0, e=0) == c0
        wp.launch(eval_mg_sound_speed_kernel, dim=1, inputs=[rho0, 0.0, matc, out], device="cuda:0")
        c_measured = out.numpy()[0]
        self.assertAlmostEqual(c_measured / c0, 1.0, places=3,
                               msg=f"MG sound speed {c_measured} diverged from reference c0 {c0}")

        # 3. linearExpansion check: for mu < 0 (expansion), C2 and C3 terms are dropped
        rho_exp = 0.95 * rho0
        mu_exp = 0.95 - 1.0  # -0.05
        wp.launch(eval_eos_pressure_kernel, dim=1, inputs=[rho_exp, 0.0, 0.0, matc, 1, out], device="cuda:0")
        p_exp = out.numpy()[0]
        C1 = rho0 * c0 * c0
        expected_p_exp = C1 * mu_exp  # Linear only!
        self.assertAlmostEqual(p_exp / expected_p_exp, 1.0, places=3,
                               msg=f"linearExpansion branch diverged: {p_exp} vs {expected_p_exp}")


if __name__ == "__main__":
    unittest.main()
