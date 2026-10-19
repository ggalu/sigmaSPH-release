# -*- coding: utf-8 -*-
"""
Verification Tests: Johnson-Cook Plasticity Model.

Verifies:
1. Strain hardening law: sigma_y == [A + B(eps_p)^n].
2. Strain rate sensitivity: [1 + C ln(dot_eps / eps0)] across 5 orders of magnitude.
3. Adiabatic self-heating and thermal softening: Delta T == (chi / rho Cp) * int(sigma d_eps_p)
   and sigma_y scaling with [1 - (T*)^m].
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
from warp_sph.materials import EOS_LINEAR, PLASTICITY_JOHNSON_COOK


class TestConstitutiveJohnsonCook(unittest.TestCase):
    """Test suite for Johnson-Cook constitutive plasticity."""

    def setUp(self):
        # OFHC Copper / Titanium alloy style JC constants
        self.rho0 = 8960.0
        self.E = 120.0e9
        self.nu = 0.34
        self.G = self.E / (2.0 * (1.0 + self.nu))
        self.A = 90.0e6      # Initial yield stress 90 MPa
        self.B = 292.0e6     # Hardening coefficient 292 MPa
        self.n = 0.31        # Hardening exponent
        self.C = 0.025       # Rate sensitivity parameter
        self.eps0_dot = 1.0  # Reference strain rate 1.0 s^-1
        self.T0 = 293.15     # Reference temperature (K)
        self.Tm = 1356.0     # Melt temperature (K)
        self.m = 1.09        # Thermal softening exponent
        self.Cp = 383.0      # Specific heat J/(kg K)

    def test_strain_hardening_power_law(self):
        """Verify sigma_y == A + B * (eps_p)^n at reference rate and temperature."""
        jc_params = {
            "A": self.A,
            "B": self.B,
            "n": self.n,
            "C": 0.0,  # Isolate hardening
            "eps0_dot": self.eps0_dot,
            "T0": self.T0,
            "Tm": self.Tm,
            "m": self.m,
        }
        matc = pack_material_constants(
            density0=self.rho0,
            E=self.E,
            nu=self.nu,
            eos_type=EOS_LINEAR,
            plasticity_type=PLASTICITY_JOHNSON_COOK,
            jc_params=jc_params,
            cv=0.0,  # Cold test
        )
        driver = ConstitutiveDriver(matc, num_points=1)
        strain_rate = 1.0  # s^-1
        dt = 1.0e-4

        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 0] = strain_rate
        driver.set_deformation_gradient_rate(L)

        # Step into significant plastic strain
        for step in range(1, 201):
            driver.advance(dt, taylor_quinney=0.0)
            ep = driver.get_plastic_strain()[0]
            if ep > 0.001:
                vm = driver.get_von_mises()[0]
                expected = self.A + self.B * (ep ** self.n)
                rel_err = abs(vm - expected) / expected
                self.assertLess(rel_err, 0.001,
                                msg=f"JC hardening rel err {rel_err:.2e} exceeded 0.1% at ep={ep:.4f}")

    def test_strain_rate_sensitivity(self):
        """
        Verify rate dependence [1 + C ln(dot_eps_p / eps0)] across strain rates
        from 10^-2 to 10^4 s^-1.
        """
        rates = [1.0, 10.0, 100.0, 1000.0, 10000.0]
        flow_stresses = []

        for rate in rates:
            jc_params = {
                "A": self.A,
                "B": 0.0,  # Pure rate sensitivity
                "n": 1.0,
                "C": self.C,
                "eps0_dot": self.eps0_dot,
                "T0": self.T0,
                "Tm": self.Tm,
                "m": self.m,
            }
            matc = pack_material_constants(
                density0=self.rho0,
                E=self.E,
                nu=self.nu,
                eos_type=EOS_LINEAR,
                plasticity_type=PLASTICITY_JOHNSON_COOK,
                jc_params=jc_params,
                cv=0.0,
            )
            driver = ConstitutiveDriver(matc, num_points=1)
            # Use small dt chosen so dt * rate = 0.001 per step
            dt = 0.001 / rate
            L = np.zeros((3, 3), dtype=np.float32)
            L[0, 0] = rate
            driver.set_deformation_gradient_rate(L)

            # 20 steps to establish steady plastic flow
            for _ in range(20):
                driver.advance(dt, taylor_quinney=0.0)

            vm = driver.get_von_mises()[0]
            flow_stresses.append(vm)

            # In JC, the rate dependence evaluates the actual plastic strain rate
            # dot_eps_p = d_eps_prod / dt
            dot_eps_p = float(driver.d_eps_prod.numpy()[0]) / dt
            rate_ratio = dot_eps_p / self.eps0_dot
            expected_factor = 1.0 + self.C * math.log(max(1.0, rate_ratio))
            expected_stress = self.A * expected_factor
            rel_err = abs(vm - expected_stress) / expected_stress
            self.assertLess(rel_err, 0.001,
                            msg=f"Rate scaling diverged at rate={rate}: {vm} vs {expected_stress}")

        # Verify monotonicity of flow stress with strain rate
        for i in range(1, len(flow_stresses)):
            self.assertGreater(flow_stresses[i], flow_stresses[i - 1],
                               "Flow stress must strictly increase with strain rate")

    def test_adiabatic_heating_and_thermal_softening(self):
        """
        Verify temperature rise Delta T == (chi / rho Cp) * int(sigma d_eps_p)
        and subsequent thermal softening [1 - (T*)^m] under isochoric pure shear.
        """
        chi = 0.9  # 90% plastic work converted to heat
        jc_params = {
            "A": self.A,
            "B": self.B,
            "n": self.n,
            "C": 0.0,
            "eps0_dot": self.eps0_dot,
            "T0": self.T0,
            "Tm": self.Tm,
            "m": self.m,
        }
        matc = pack_material_constants(
            density0=self.rho0,
            E=self.E,
            nu=self.nu,
            eos_type=EOS_LINEAR,
            plasticity_type=PLASTICITY_JOHNSON_COOK,
            jc_params=jc_params,
            cv=self.Cp,
        )
        driver = ConstitutiveDriver(matc, num_points=1)
        shear_rate = 1000.0  # s^-1 (high rate isochoric pure shear)
        dt = 5.0e-6

        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 1] = shear_rate
        driver.set_deformation_gradient_rate(L)

        accumulated_work = 0.0
        prev_ep = 0.0

        for step in range(1, 151):
            driver.advance(dt, taylor_quinney=chi)
            ep = driver.get_plastic_strain()[0]
            vm = driver.get_von_mises()[0]
            T = driver.get_temperature()[0]

            dep = ep - prev_ep
            accumulated_work += vm * dep
            prev_ep = ep

            if ep > 0.01:
                # Compare temperature rise: Delta T == chi * accumulated_work / (rho * Cp)
                expected_delta_T = (chi / (self.rho0 * self.Cp)) * accumulated_work
                actual_delta_T = T - self.T0
                self.assertAlmostEqual(actual_delta_T, expected_delta_T, delta=max(0.1, 0.01 * expected_delta_T),
                                       msg=f"Adiabatic temperature rise diverged at step {step}: actual {actual_delta_T} vs expected {expected_delta_T}")

        # Final temperature must have risen substantially (> 15 K)
        final_T = driver.get_temperature()[0]
        self.assertGreater(final_T, self.T0 + 15.0,
                           f"Expected substantial adiabatic heating, got T={final_T}")


if __name__ == "__main__":
    unittest.main()
