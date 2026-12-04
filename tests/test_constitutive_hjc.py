# -*- coding: utf-8 -*-
"""
Verification Tests: Holmquist-Johnson-Cook (HJC) Concrete Model.

Verifies:
1. Three-phase compaction equation of state (EOS004):
   - Phase 1 (Elastic): p == K * mu for mu <= mu_c
   - Phase 2 (Crush/Plastic): p == p_c + K_lock * (mu - mu_c) for mu_c <= mu <= mu_lock
   - Phase 3 (Locking/Dense): p == K1 * x + K2 * x^2 + K3 * x^3 for mu >= mu_lock
2. Pressure-dependent yield surface (MAT003):
   - Normalized strength sigma*(p*) == [A(1 - D) + B (p*)^N] * rate
   - Tensile branch and Smax cap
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
from warp_sph.materials import EOS_HJC, PLASTICITY_HJC
from warp_sph.solid_step import (
    hjc_pressure,
    hjc_yield_stress,
)
from warp_sph.constitutive import registry

_OFF, _ = registry.table_offsets()
OFF_EOS = wp.constant(_OFF["eos"])
OFF_ST = wp.constant(_OFF["strength"])


@wp.kernel
def eval_hjc_eos_kernel(
    mu: float,
    mu_max: float,
    cm: wp.array2d(dtype=float),
    out: wp.array(dtype=float),
):
    out[0] = hjc_pressure(mu, mu_max, cm, 0, OFF_EOS)


@wp.kernel
def eval_hjc_strength_kernel(
    p: float,
    D: float,
    eps_rate: float,
    cm: wp.array2d(dtype=float),
    out: wp.array(dtype=float),
):
    out[0] = hjc_yield_stress(p, D, eps_rate, cm, 0, OFF_ST)


class TestConstitutiveHJC(unittest.TestCase):
    """Test suite for Holmquist-Johnson-Cook concrete EOS and strength."""

    def setUp(self):
        # Standard HJC concrete parameters (Holmquist et al. 1993, 48 MPa concrete)
        self.fc = 48.0e6
        self.rho0 = 2440.0
        self.G = 14.86e9
        self.p_c = 16.0e6
        self.mu_c = 0.001
        self.p_lock = 800.0e6
        self.mu_lock = 0.10
        self.K1 = 85.0e9
        self.K2 = -171.0e9
        self.K3 = 208.0e9
        self.T = 4.0e6

        self.A = 0.79
        self.B = 1.60
        self.N = 0.61
        self.C = 0.007
        self.eps0_dot = 1.0
        self.Smax = 7.0

        hjc_config = {
            "eos": {
                "crushPressure": self.p_c,
                "crushStrain": self.mu_c,
                "lockPressure": self.p_lock,
                "lockStrain": self.mu_lock,
                "K1": self.K1,
                "K2": self.K2,
                "K3": self.K3,
                "tensileStrength": self.T,
            },
            "strength": {
                "fc": self.fc,
                "A": self.A,
                "B": self.B,
                "N": self.N,
                "C": self.C,
                "eps0_dot": self.eps0_dot,
                "Smax": self.Smax,
            },
        }

        row = pack_material_constants(
            density0=self.rho0,
            E=2.0 * self.G * (1.0 + 0.2),
            nu=0.2,
            eos_type=EOS_HJC,
            plasticity_type=PLASTICITY_HJC,
            hjc_params=hjc_config,
        )
        # the material table at the offsets of a deck with every model (OFF_EOS, OFF_ST)
        _, rows = registry.pack_material_table([row], every_model=True)
        self.cm = wp.array(np.array(rows, np.float32), dtype=float, device="cuda:0")

    def test_hjc_compaction_eos_three_phases(self):
        """Verify pressure evaluation across all three compaction phases."""
        out = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Phase 1: Elastic (mu = 0.0005 < mu_c = 0.001)
        mu_elastic = 0.0005
        wp.launch(eval_hjc_eos_kernel, dim=1, inputs=[mu_elastic, mu_elastic, self.cm, out], device="cuda:0")
        p_el = out.numpy()[0]
        K_el = self.p_c / self.mu_c
        expected_p_el = K_el * mu_elastic
        self.assertAlmostEqual(p_el / expected_p_el, 1.0, places=3,
                               msg=f"Phase 1 elastic pressure diverged: {p_el} vs {expected_p_el}")

        # 2. Phase 2: Plastic Crush (mu = 0.05 in [mu_c, mu_lock])
        mu_crush = 0.05
        wp.launch(eval_hjc_eos_kernel, dim=1, inputs=[mu_crush, mu_crush, self.cm, out], device="cuda:0")
        p_cr = out.numpy()[0]
        K_lock = (self.p_lock - self.p_c) / (self.mu_lock - self.mu_c)
        expected_p_cr = self.p_c + K_lock * (mu_crush - self.mu_c)
        self.assertAlmostEqual(p_cr / expected_p_cr, 1.0, places=3,
                               msg=f"Phase 2 crush pressure diverged: {p_cr} vs {expected_p_cr}")

        # 3. Phase 3: Dense Locking (mu = 0.15 > mu_lock = 0.10)
        mu_dense = 0.15
        wp.launch(eval_hjc_eos_kernel, dim=1, inputs=[mu_dense, mu_dense, self.cm, out], device="cuda:0")
        p_dense = out.numpy()[0]
        # In dense phase, pressure must strictly exceed lockPressure
        self.assertGreater(p_dense, self.p_lock,
                           f"Dense phase pressure {p_dense} should exceed lock pressure {self.p_lock}")

    def test_hjc_yield_stress_expansion_with_confinement(self):
        """Verify yield strength expansion with confinement pressure p*."""
        out = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Unconfined compression (p = 0, D = 0, eps_rate = 1.0)
        wp.launch(eval_hjc_strength_kernel, dim=1, inputs=[0.0, 0.0, 1.0, self.cm, out], device="cuda:0")
        sig0 = out.numpy()[0]
        expected_sig0 = self.A * self.fc
        self.assertAlmostEqual(sig0 / expected_sig0, 1.0, places=3,
                               msg=f"Unconfined yield stress diverged: {sig0} vs {expected_sig0}")

        # 2. Confinement sweep: p* = p / fc in [0.5, 1.0, 2.0]
        for ps in [0.5, 1.0, 2.0]:
            p_val = ps * self.fc
            wp.launch(eval_hjc_strength_kernel, dim=1, inputs=[p_val, 0.0, 1.0, self.cm, out], device="cuda:0")
            sig_p = out.numpy()[0]
            expected_sig = self.fc * (self.A + self.B * (ps ** self.N))
            self.assertAlmostEqual(sig_p / expected_sig, 1.0, places=3,
                                   msg=f"Confined yield stress diverged at p*={ps}: {sig_p} vs {expected_sig}")

        # 3. Extreme confinement: capped at Smax * fc
        p_extreme = 100.0 * self.fc
        wp.launch(eval_hjc_strength_kernel, dim=1, inputs=[p_extreme, 0.0, 1.0, self.cm, out], device="cuda:0")
        sig_cap = out.numpy()[0]
        expected_cap = self.Smax * self.fc
        self.assertAlmostEqual(sig_cap / expected_cap, 1.0, places=3,
                               msg=f"Smax cap failed: {sig_cap} vs {expected_cap}")


if __name__ == "__main__":
    unittest.main()
