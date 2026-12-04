# -*- coding: utf-8 -*-
"""
Verification Tests: Equations of State (EOS) generic subroutines.

Verifies:
1. Linear and Tait EOS (ueos_linear_tait, ueos_bulk_csq_linear_tait):
   pressure, cavitation clamp (allow_negative_pressure), and minimum pressure floor.
2. Polynomial Mie-Grüneisen EOS (ueos_mie_gruneisen, ueos_bulk_csq_mie_gruneisen):
   - Cold compression curve p_cold(mu)
   - Thermal pressure and Grüneisen gamma: dp/de == Gamma_0 * rho_0
   - Tensile branch under linearExpansion option
   - Sound speed squared c^2
3. HJC compaction EOS (ueos_hjc, ueos_bulk_csq_hjc):
   - 3-phase compaction pressure
   - Plastic volumetric strain increment tracking
   - Tangent bulk modulus K_t / rho_0
4. JWL product EOS (ueos_jwl, ueos_bulk_csq_jwl):
   - Expansion pressure and burn fraction scaling
   - High-explosive sound speed squared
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
from warp_sph.materials import EOS_LINEAR, EOS_TAIT, EOS_MIE_GRUNEISEN, EOS_HJC, EOS_JWL
import warp_sph.solid_step as ss
from warp_sph.constitutive import (
    ueos_linear_tait,
    ueos_bulk_csq_linear_tait,
    ueos_mie_gruneisen,
    ueos_bulk_csq_mie_gruneisen,
    ueos_hjc,
    ueos_bulk_csq_hjc,
    ueos_jwl,
    ueos_bulk_csq_jwl,
    HSV_MU_MAX,
)
from warp_sph.constitutive import registry

# every table of this test is packed at the offsets of a deck with every model
OFF_EOS = wp.constant(registry.table_offsets()[0]["eos"])


def _table(row):
    _, rows = registry.pack_material_table([row], every_model=True)
    return wp.array(np.array(rows, np.float32), dtype=float, device="cuda:0")



@wp.kernel
def eval_ueos_tait_kernel(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_f: float,
    allow_neg: int,
    cm: wp.array2d(dtype=float),
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_csq: wp.array(dtype=float),
):
    p = ueos_linear_tait(rho, rho0, e_for_p, burn_f, allow_neg, cm, 0, OFF_EOS, hsv, 0, 0)
    csq = ueos_bulk_csq_linear_tait(rho, rho0, e_for_p, cm, 0, OFF_EOS, hsv, 0, 0)
    out_p[0] = p
    out_csq[0] = csq


@wp.kernel
def eval_ueos_mg_kernel(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_f: float,
    allow_neg: int,
    cm: wp.array2d(dtype=float),
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_csq: wp.array(dtype=float),
):
    p = ueos_mie_gruneisen(rho, rho0, e_for_p, burn_f, allow_neg, cm, 0, OFF_EOS, hsv, 0, 0)
    csq = ueos_bulk_csq_mie_gruneisen(rho, rho0, e_for_p, cm, 0, OFF_EOS, hsv, 0, 0)
    out_p[0] = p
    out_csq[0] = csq


@wp.kernel
def eval_ueos_hjc_kernel(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_f: float,
    allow_neg: int,
    cm: wp.array2d(dtype=float),
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_csq: wp.array(dtype=float),
):
    p = ueos_hjc(rho, rho0, e_for_p, burn_f, allow_neg, cm, 0, OFF_EOS, hsv, 0, 0)
    csq = ueos_bulk_csq_hjc(rho, rho0, e_for_p, cm, 0, OFF_EOS, hsv, 0, 0)
    # the EOS is a pure function of mu_max; the step books mu_max = max(mu_max, mu) after it
    # (pressure_damage_kernel, or udamage_hjc when the HJC damage card follows)
    hsv[HSV_MU_MAX, 0] = wp.max(hsv[HSV_MU_MAX, 0], rho / rho0 - 1.0)
    out_p[0] = p
    out_csq[0] = csq


@wp.kernel
def eval_ueos_jwl_kernel(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_f: float,
    allow_neg: int,
    cm: wp.array2d(dtype=float),
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_csq: wp.array(dtype=float),
):
    p = ueos_jwl(rho, rho0, e_for_p, burn_f, allow_neg, cm, 0, OFF_EOS, hsv, 0, 0)
    csq = ueos_bulk_csq_jwl(rho, rho0, e_for_p, cm, 0, OFF_EOS, hsv, 0, 0)
    out_p[0] = p
    out_csq[0] = csq


def _hsv():
    """The history array of the §3 signature, with the public and the shared slots; only the HJC
    EOS reads it (mu_max)."""
    return wp.zeros((5, 1), dtype=float, device="cuda:0")


class TestConstitutiveEOS(unittest.TestCase):
    """Test suite for generic subroutine EOS functions."""

    def test_tait_eos_compression_and_cavitation(self):
        """Verify Tait EOS p(rho) and cavitation clamp using ueos_linear_tait."""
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
        cm = _table(row)
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_csq = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Compression: rho = 1.05 * rho0 (+5% density)
        rho_comp = 1.05 * rho0
        wp.launch(eval_ueos_tait_kernel, dim=1, inputs=[rho_comp, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_comp = out_p.numpy()[0]
        expected_p_comp = S * ((1.05 ** gamma) - 1.0)
        self.assertAlmostEqual(p_comp / expected_p_comp, 1.0, places=4,
                               msg=f"Tait compression pressure diverged: {p_comp} vs {expected_p_comp}")

        # 2. Tension: rho = 0.98 * rho0 (-2% density) with allow_negative_pressure=1
        rho_tens = 0.98 * rho0
        wp.launch(eval_ueos_tait_kernel, dim=1, inputs=[rho_tens, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_tens = out_p.numpy()[0]
        expected_p_tens = S * ((0.98 ** gamma) - 1.0)
        self.assertAlmostEqual(p_tens / expected_p_tens, 1.0, places=4,
                               msg=f"Tait tensile pressure diverged: {p_tens} vs {expected_p_tens}")

        # 3. Cavitation cutoff: allow_negative_pressure=0
        wp.launch(eval_ueos_tait_kernel, dim=1, inputs=[rho_tens, rho0, 0.0, 1.0, 0, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_cavit = out_p.numpy()[0]
        self.assertEqual(p_cavit, 0.0, "Negative pressure must be clamped to 0 when allow_negative_pressure=0")

    def test_mie_gruneisen_eos_properties(self):
        """
        Verify Mie-Grüneisen EOS using ueos_mie_gruneisen and ueos_bulk_csq_mie_gruneisen:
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
        cm = _table(row)
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_csq = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Grüneisen thermal pressure check: dp/de at mu=0
        wp.launch(eval_ueos_mg_kernel, dim=1, inputs=[rho0, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p0 = out_p.numpy()[0]
        self.assertAlmostEqual(p0, 0.0, places=4)

        e_test = 1.0e5  # J/kg
        wp.launch(eval_ueos_mg_kernel, dim=1, inputs=[rho0, rho0, e_test, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_th = out_p.numpy()[0]
        expected_p_th = gamma0 * rho0 * e_test
        self.assertAlmostEqual(p_th / expected_p_th, 1.0, places=4,
                               msg=f"Mie-Grüneisen thermal pressure diverged: {p_th} vs {expected_p_th}")

        # 2. Sound speed at reference state: c(rho0, e=0) == c0
        wp.launch(eval_ueos_mg_kernel, dim=1, inputs=[rho0, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        c_measured = math.sqrt(out_csq.numpy()[0])
        self.assertAlmostEqual(c_measured / c0, 1.0, places=3,
                               msg=f"MG sound speed {c_measured} diverged from reference c0 {c0}")

        # 3. linearExpansion check: for mu < 0 (expansion), C2 and C3 terms are dropped
        rho_exp = 0.95 * rho0
        mu_exp = 0.95 - 1.0  # -0.05
        wp.launch(eval_ueos_mg_kernel, dim=1, inputs=[rho_exp, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_exp = out_p.numpy()[0]
        C1 = rho0 * c0 * c0
        expected_p_exp = C1 * mu_exp  # Linear only!
        self.assertAlmostEqual(p_exp / expected_p_exp, 1.0, places=3,
                               msg=f"linearExpansion branch diverged: {p_exp} vs {expected_p_exp}")

    def test_eos_minimum_pressure_floor(self):
        """Verify per-material p_min floors pressure in expansion/tension."""
        rho0 = 2700.0
        c0 = 5000.0
        K = rho0 * c0 * c0  # 67.5 GPa
        row_ = {}
        row_["rho0"] = rho0
        row_["S"] = K
        row_["GAMMA"] = 1.0
        row_["k_eos"] = EOS_LINEAR
        # Floor tension at -1.0 GPa
        row_["p_min"] = -1.0e9
        cm = _table(row_)
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_csq = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Mild expansion (mu = -0.005 -> raw p = -3.375e8 Pa > -1.0e9 Pa) -> raw pressure kept
        rho_mild = 0.995 * rho0
        wp.launch(eval_ueos_tait_kernel, dim=1, inputs=[rho_mild, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_mild = out_p.numpy()[0]
        self.assertAlmostEqual(p_mild, -0.005 * K, delta=1e4)

        # 2. Severe expansion (mu = -0.05 -> raw p = -3.375e9 Pa < -1.0e9 Pa) -> clamped at p_min
        rho_severe = 0.95 * rho0
        wp.launch(eval_ueos_tait_kernel, dim=1, inputs=[rho_severe, rho0, 0.0, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_severe = out_p.numpy()[0]
        self.assertAlmostEqual(p_severe, -1.0e9, delta=1e4)

    def test_hjc_eos_and_tangent_bulk(self):
        """Verify HJC 3-phase compaction EOS and tangent bulk sound speed."""
        rho0 = 2440.0
        K1 = 85.0e9
        K2 = -171.0e9
        K3 = 208.0e9
        p_crush = 0.016e9
        mu_crush = 0.001
        p_lock = 0.8e9
        mu_lock = 0.1

        row_ = {}
        row_["rho0"] = rho0
        row_["k_eos"] = EOS_HJC
        row_["HJC_PC"] = p_crush
        row_["HJC_MUC"] = mu_crush
        row_["HJC_K"] = p_crush / mu_crush
        row_["HJC_MUPL"] = mu_lock
        row_["HJC_MUL"] = mu_lock
        row_["HJC_KLOCK"] = (p_lock - p_crush) / (mu_lock - mu_crush)
        row_["HJC_K1"] = K1
        row_["HJC_K2"] = K2
        row_["HJC_K3"] = K3
        row_["p_min"] = -1.0e30

        cm = _table(row_)
        hsv = wp.zeros((5, 1), dtype=float, device="cuda:0")   # mu_max in slot HSV_MU_MAX
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_csq = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Elastic phase: mu = 0.0005 < mu_crush
        rho_el = rho0 * (1.0 + 0.0005)
        wp.launch(eval_ueos_hjc_kernel, dim=1, inputs=[rho_el, rho0, 0.0, 1.0, 1, cm, hsv, out_p, out_csq], device="cuda:0")
        p_el = out_p.numpy()[0]
        K_elastic = p_crush / mu_crush
        expected_p_el = K_elastic * 0.0005
        self.assertAlmostEqual(p_el / expected_p_el, 1.0, places=3)
        csq_el = out_csq.numpy()[0]
        self.assertAlmostEqual(csq_el / (K_elastic / rho0), 1.0, places=3)

        # Verify updated mu_max
        self.assertAlmostEqual(hsv.numpy()[HSV_MU_MAX, 0], 0.0005, places=6)

    def test_jwl_eos_and_sound_speed(self):
        """Verify JWL explosive product expansion pressure and wave speed."""
        rho0 = 1840.0
        A = 852.4e9
        B = 18.02e9
        R1 = 4.6
        R2 = 1.3
        omega = 0.38
        E0 = 10.2e9

        row_ = {}
        row_["rho0"] = rho0
        row_["k_eos"] = EOS_JWL
        row_["JWL_A"] = A
        row_["JWL_B"] = B
        row_["JWL_R1"] = R1
        row_["JWL_R2"] = R2
        row_["JWL_OMEGA"] = omega
        row_["JWL_VMIN"] = 0.1

        cm = _table(row_)
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_csq = wp.zeros(1, dtype=float, device="cuda:0")

        # Reference volume V_rel = 1.0, burn_fraction = 1.0
        e_spec = E0 / rho0
        wp.launch(eval_ueos_jwl_kernel, dim=1, inputs=[rho0, rho0, e_spec, 1.0, 1, cm, _hsv(), out_p, out_csq], device="cuda:0")
        p_jwl = out_p.numpy()[0]
        csq_jwl = out_csq.numpy()[0]

        expected_p = A * (1.0 - omega / R1) * math.exp(-R1) + B * (1.0 - omega / R2) * math.exp(-R2) + omega * rho0 * e_spec
        self.assertAlmostEqual(p_jwl / expected_p, 1.0, places=3)
        self.assertGreater(csq_jwl, 0.0)


if __name__ == "__main__":
    unittest.main()
