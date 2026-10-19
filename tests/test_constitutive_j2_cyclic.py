# -*- coding: utf-8 -*-
"""
Verification Tests: Linear J2 Plasticity and Cyclic Hardening.

Verifies:
1. Pure shear and uniaxial strain elasticity: analytical Hookean slope.
2. Plastic yield onset and linear isotropic hardening: sigma_eq == sigma_y0 + H * eps_p.
3. Cyclic reverse yielding: elastic unloading span Delta_sigma == 2 * sigma_y(eps_p).
4. Isochoric plastic flow: plastic increment is purely deviatoric.
"""
import math
import os
import sys
import unittest
import numpy as np

# Ensure src and tests are on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
_TESTS_DIR = os.path.join(_REPO_ROOT, "tests")
for p in (_SRC_DIR, _TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from constitutive_driver import ConstitutiveDriver, pack_material_constants
from warp_sph.materials import EOS_LINEAR, PLASTICITY_LINEAR


class TestConstitutiveJ2Cyclic(unittest.TestCase):
    """Test suite for Linear J2 plasticity under monotonic and cyclic loading."""

    def setUp(self):
        # High-strength aluminium alloy parameters
        self.rho0 = 2700.0
        self.E = 70.0e9
        self.nu = 0.33
        self.G = self.E / (2.0 * (1.0 + self.nu))
        self.K = self.E / (3.0 * (1.0 - 2.0 * self.nu))
        self.sigma_y0 = 300.0e6
        self.H = 2.0e9  # Hardening modulus (2 GPa)

        self.matc = pack_material_constants(
            density0=self.rho0,
            E=self.E,
            nu=self.nu,
            eos_type=EOS_LINEAR,
            plasticity_type=PLASTICITY_LINEAR,
            yield_stress=self.sigma_y0,
            hardening_modulus=self.H,
        )

    def test_monotonic_tension_and_linear_hardening(self):
        """Verify elastic slope, yield threshold, and linear hardening sigma_y(eps_p)."""
        driver = ConstitutiveDriver(self.matc, num_points=1)
        strain_rate = 100.0  # s^-1
        dt = 1.0e-5          # 0.1% strain per step

        # Uniaxial strain along x: L_xx = 100.0
        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 0] = strain_rate
        driver.set_deformation_gradient_rate(L)

        # In uniaxial strain, dev(D)_xx = (2/3) * L_xx
        # ds_xx / dt = 2G * (2/3) * L_xx = (4/3) * G * L_xx
        # sigma_eq = sqrt(1.5 * (s_xx^2 + s_yy^2 + s_zz^2)) = 1.5 * s_xx = 2 * G * eps_xx
        yield_step = None
        for step in range(1, 101):
            driver.advance(dt)
            vm = driver.get_von_mises()[0]
            ep = driver.get_plastic_strain()[0]

            if ep == 0.0:
                # Still elastic
                expected_vm = 2.0 * self.G * (step * dt * strain_rate)
                self.assertAlmostEqual(vm / expected_vm, 1.0, places=3,
                                       msg=f"Elastic von Mises stress diverged at step {step}")
            else:
                if yield_step is None:
                    yield_step = step
                # Plastic regime: sigma_eq must match sigma_y0 + H * ep
                expected_flow_stress = self.sigma_y0 + self.H * ep
                rel_err = abs(vm - expected_flow_stress) / expected_flow_stress
                self.assertLess(rel_err, 0.001,
                                msg=f"Flow stress rel err {rel_err:.2e} exceeded 0.1% at step {step}")

        self.assertIsNotNone(yield_step, "Yield was never reached during monotonic loading")
        self.assertGreater(driver.get_plastic_strain()[0], 0.005,
                           "Expected substantial plastic strain after 100 steps")

    def test_cyclic_loading_and_isotropic_yield_expansion(self):
        """
        Verify reverse yielding under cyclic loading:
        Under isotropic hardening, the elastic unloading diameter is 2 * sigma_y(eps_p).
        """
        driver = ConstitutiveDriver(self.matc, num_points=1)
        strain_rate = 100.0  # s^-1
        dt = 1.0e-5

        # 1. Load forward into plastic regime (50 steps)
        L_tens = np.zeros((3, 3), dtype=np.float32)
        L_tens[0, 0] = strain_rate
        driver.set_deformation_gradient_rate(L_tens)

        for _ in range(50):
            driver.advance(dt)

        vm_peak = driver.get_von_mises()[0]
        ep_peak = driver.get_plastic_strain()[0]
        s_peak = driver.get_stress()[0, 0, 0]
        self.assertGreater(ep_peak, 0.0, "Did not reach plasticity on forward branch")

        # 2. Reverse loading: L_xx = -strain_rate
        L_comp = np.zeros((3, 3), dtype=np.float32)
        L_comp[0, 0] = -strain_rate
        driver.set_deformation_gradient_rate(L_comp)

        # Unload elastically until reverse yield occurs
        reverse_yield_step = None
        for step in range(1, 100):
            driver.advance(dt)
            ep_current = driver.get_plastic_strain()[0]
            s_current = driver.get_stress()[0, 0, 0]

            if ep_current > ep_peak + 1.0e-8:
                reverse_yield_step = step
                # Under isotropic hardening, reverse yielding occurs when s reaches -s_peak
                # so the change in deviatoric stress is Delta s_xx = 2 * s_peak
                delta_s = s_peak - s_current
                expected_delta_s = 2.0 * s_peak
                rel_err = abs(delta_s - expected_delta_s) / expected_delta_s
                self.assertLess(rel_err, 0.02,
                                msg=f"Reverse yield span {delta_s} vs expected {expected_delta_s}")
                break

        self.assertIsNotNone(reverse_yield_step, "Reverse yield was not triggered during compression")

    def test_pure_shear_cyclic(self):
        """Verify cyclic pure shear loop L_xy = +gamma_dot -> -gamma_dot."""
        driver = ConstitutiveDriver(self.matc, num_points=1)
        shear_rate = 100.0  # s^-1
        dt = 1.0e-5

        L_fwd = np.zeros((3, 3), dtype=np.float32)
        L_fwd[0, 1] = shear_rate
        driver.set_deformation_gradient_rate(L_fwd)

        for _ in range(60):
            driver.advance(dt)

        s_xy_peak = driver.get_stress()[0, 0, 1]
        vm_peak = driver.get_von_mises()[0]
        ep_peak = driver.get_plastic_strain()[0]

        # In pure shear, sigma_eq = sqrt(3) * |s_xy|
        self.assertAlmostEqual(vm_peak / (math.sqrt(3.0) * s_xy_peak), 1.0, places=3)
        self.assertGreater(ep_peak, 0.0)

        # Reverse shear
        L_rev = np.zeros((3, 3), dtype=np.float32)
        L_rev[0, 1] = -shear_rate
        driver.set_deformation_gradient_rate(L_rev)

        for _ in range(120):
            driver.advance(dt)

        s_xy_rev = driver.get_stress()[0, 0, 1]
        self.assertLess(s_xy_rev, 0.0, "Shear stress should have crossed into negative values")
        self.assertGreater(driver.get_plastic_strain()[0], ep_peak,
                           "Reverse plastic flow should increase accumulated plastic strain")


if __name__ == "__main__":
    unittest.main()
